import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import { loadEnv } from '../src/config/env.js';
import { createAgentClient } from '../src/services/agentClient.service.js';
import { createImageStorageService } from '../src/services/imageStorage.service.js';
import { createLesionService } from '../src/services/lesion.service.js';
import { ApiError } from '../src/utils/ApiError.js';

const USER_A = '507f1f77bcf86cd799439011';

// Valid minimal 1x1 PNG
const TINY_PNG = Buffer.from(
  '89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de0000000c4944415408d763f8cfc000000301010018dd8db00000000049454e44ae426082',
  'hex',
);
// Truncated PNG stub with valid magic bytes only (for H6)
const TRUNCATED_PNG = Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), Buffer.from('garbage_bytes')]);

function makeEnv(storageLocalDir) {
  return loadEnv({
    NODE_ENV: 'test',
    PORT: '5000',
    MONGODB_URI: 'mongodb://localhost:27017/skin_lesion_agent_test',
    JWT_SECRET: 'test_audit_fix_secret_key_long_enough',
    FRONTEND_URL: 'http://localhost:5173',
    AGENT_SERVICE_URL: 'http://localhost:8000',
    STORAGE_LOCAL_DIR: storageLocalDir,
    INTERNAL_SERVICE_TOKEN: 'internal-audit-token',
    LOG_LEVEL: 'error',
  });
}

function makeQuery(val) {
  const q = {
    sort() { return q; },
    select() { return q; },
    lean() { return Promise.resolve(val); },
    then(res, rej) { return Promise.resolve(val).then(res, rej); },
  };
  return q;
}

function matches(doc, query = {}) {
  return Object.entries(query).every(([key, value]) => {
    if (value === null) return doc[key] === null || doc[key] === undefined;
    if (key.includes('.')) {
      const parts = key.split('.');
      let cur = doc;
      for (const p of parts) cur = cur?.[p];
      return cur === value;
    }
    return String(doc[key]) === String(value);
  });
}

function makeAtomicStores() {
  let seq = 1;
  const oid = () => `707f1f77bcf86cd79943${String(seq++).padStart(4, '0')}`;
  const lesions = [];
  const records = [];
  const comparisons = [];

  const makeModel = (col) => ({
    async create(data) {
      const now = new Date();
      const doc = { _id: oid(), ...structuredClone(data), createdAt: now, updatedAt: now };
      col.push(doc);
      return doc;
    },
    findOne(q) {
      return makeQuery(col.find((d) => matches(d, q)) ?? null);
    },
    find(q) {
      return makeQuery(col.filter((d) => matches(d, q)));
    },
    async findOneAndUpdate(q, update = {}, opts = {}) {
      const doc = col.find((d) => matches(d, q));
      if (!doc) return null;
      const before = structuredClone(doc);
      if (update.$set) {
        for (const [k, v] of Object.entries(update.$set)) doc[k] = structuredClone(v);
      }
      if (update.$inc) {
        for (const [k, v] of Object.entries(update.$inc)) doc[k] = (doc[k] || 0) + v;
      }
      if (update.$max) {
        for (const [k, v] of Object.entries(update.$max)) {
          const cur = doc[k] ? new Date(doc[k]).getTime() : -Infinity;
          if (new Date(v).getTime() > cur) doc[k] = v;
        }
      }
      if (update.$push) {
        for (const [k, v] of Object.entries(update.$push)) {
          if (!Array.isArray(doc[k])) doc[k] = [];
          doc[k].push(structuredClone(v));
        }
      }
      doc.updatedAt = new Date();
      const returnAfter = opts.returnDocument ? opts.returnDocument === 'after' : Boolean(opts.new);
      return returnAfter ? doc : before;
    },
    async deleteOne(q) {
      const idx = col.findIndex((d) => matches(d, q));
      if (idx === -1) return { deletedCount: 0 };
      col.splice(idx, 1);
      return { deletedCount: 1 };
    },
  });

  return {
    lesions,
    records,
    comparisons,
    LesionModel: makeModel(lesions),
    LesionRecordModel: makeModel(records),
    LesionComparisonModel: makeModel(comparisons),
  };
}

function makeGoodAgentClient(overrides = {}) {
  return {
    async assessUploadedImage() {
      return {
        imageQuality: { overall_status: 'acceptable', validation: { width: 1, height: 1 } },
        analysisResults: { overall_reliability: 'reliable' },
        warnings: [],
        imageValidationStatus: 'validated',
      };
    },
    async compareLesionImages(args) {
      return {
        comparison_id: args.comparisonId,
        lesion_id: args.lesionId,
        previous_record_id: args.previousRecord.recordId,
        current_record_id: args.currentRecord.recordId,
        comparison_timestamp: new Date().toISOString(),
        user_confirmed_same_lesion: true,
        reliability: 'reliable',
        reliability_reasons: ['ok'],
        previous_image_quality: { overall_status: 'acceptable' },
        current_image_quality: { overall_status: 'acceptable' },
        alignment: { status: 'succeeded', is_reliable: true, inlier_matches: 15 },
        detected_differences: { color_difference: { status: 'measured' }, shape_boundary_difference: { status: 'measured' } },
        unavailable_measurements: [],
        warnings: [],
        limitations: ['Photographic only.'],
        artifacts: {
          previous_png_b64: TINY_PNG.toString('base64'),
          current_png_b64: TINY_PNG.toString('base64'),
          difference_png_b64: TINY_PNG.toString('base64'),
        },
        disclaimer: 'Educational use only.',
      };
    },
    ...overrides,
  };
}

function pngFile(buffer = TINY_PNG, originalname = 'photo.png') {
  return { buffer, originalname, mimetype: 'image/png' };
}

describe('Phase 5 Audit Corrections — Backend Regression Suite', () => {
  let tempDir;
  let env;

  before(async () => {
    tempDir = await fs.mkdtemp(path.join(os.tmpdir(), 'dg-p5-audit-'));
    env = makeEnv(tempDir);
  });

  after(async () => {
    if (tempDir) await fs.rm(tempDir, { recursive: true, force: true });
  });

  it('H1: compensates orphaned files and rolled-back DB records on partial failures and preserves original error if cleanup fails', async () => {
    const stores = makeAtomicStores();
    const deletedKeys = [];
    const loggedErrors = [];
    const baseStorage = createImageStorageService({ baseDir: tempDir });
    const spyStorage = {
      ...baseStorage,
      async deleteIfExists(key) {
        deletedKeys.push(key);
        return baseStorage.deleteIfExists(key);
      },
    };
    const logger = {
      error: (msg, meta) => loggedErrors.push({ msg, meta }),
      warn: () => {},
    };

    // 1. Lesion creation fails after image storage -> file cleaned up
    const origLesionCreate = stores.LesionModel.create;
    stores.LesionModel.create = async () => {
      throw new Error('LESION_DB_DOWN');
    };
    const svc1 = createLesionService(env, {
      ...stores,
      storageService: spyStorage,
      agentClient: makeGoodAgentClient(),
      logger,
    });
    await assert.rejects(
      () => svc1.createLesion({ userId: USER_A, name: 'Fail1', imageFile: pngFile() }),
      /LESION_DB_DOWN/,
    );
    assert.equal(deletedKeys.length, 1);
    assert.equal(await baseStorage.exists(deletedKeys[0]), false);
    stores.LesionModel.create = origLesionCreate;

    // 2. Initial record creation fails after lesion creation -> lesion rolled back AND file cleaned up
    const origRecCreate = stores.LesionRecordModel.create;
    stores.LesionRecordModel.create = async () => {
      throw new Error('RECORD_DB_DOWN');
    };
    await assert.rejects(
      () => svc1.createLesion({ userId: USER_A, name: 'Fail2', imageFile: pngFile() }),
      /RECORD_DB_DOWN/,
    );
    assert.equal(stores.lesions.length, 0);
    assert.equal(deletedKeys.length, 2);
    stores.LesionRecordModel.create = origRecCreate;

    // 3. Cleanup failure itself is logged AND original DB error is preserved
    const failCleanupStorage = {
      ...baseStorage,
      async deleteIfExists() {
        throw new Error('UNLINK_FAILED');
      },
    };
    stores.LesionModel.create = async () => {
      throw new Error('PRIMARY_DB_ERROR');
    };
    const svcFailCleanup = createLesionService(env, {
      ...stores,
      storageService: failCleanupStorage,
      agentClient: makeGoodAgentClient(),
      logger,
    });
    await assert.rejects(
      () => svcFailCleanup.createLesion({ userId: USER_A, name: 'Fail3', imageFile: pngFile() }),
      /PRIMARY_DB_ERROR/,
    );
    assert.ok(loggedErrors.some((e) => e.msg.includes('orphaned file')));
    stores.LesionModel.create = origLesionCreate;

    // 4. addImageRecord parent update fails -> record rolled back & file cleaned up
    const created = await svc1.createLesion({ userId: USER_A, name: 'Stable' });
    const origFindAndUpdate = stores.LesionModel.findOneAndUpdate;
    stores.LesionModel.findOneAndUpdate = async (q, update, opts) => {
      if (update.$inc) throw new Error('PARENT_UPDATE_FAIL');
      return origFindAndUpdate(q, update, opts);
    };
    await assert.rejects(
      () => svc1.addImageRecord({ userId: USER_A, lesionId: created.lesion.lesionId, imageFile: pngFile() }),
      /PARENT_UPDATE_FAIL/,
    );
    assert.equal(stores.records.length, 0);
    stores.LesionModel.findOneAndUpdate = origFindAndUpdate;

    // 5. Comparison DB creation fails -> artifacts cleaned up
    const r1 = await svc1.addImageRecord({ userId: USER_A, lesionId: created.lesion.lesionId, imageFile: pngFile() });
    const r2 = await svc1.addImageRecord({ userId: USER_A, lesionId: created.lesion.lesionId, imageFile: pngFile() });
    const prevDeletedCount = deletedKeys.length;
    stores.LesionComparisonModel.create = async () => {
      throw new Error('CMP_DB_DOWN');
    };
    await assert.rejects(
      () =>
        svc1.requestComparison({
          userId: USER_A,
          lesionId: created.lesion.lesionId,
          previousRecordId: r1.record.recordId,
          currentRecordId: r2.record.recordId,
          confirmSameLesion: true,
        }),
      /CMP_DB_DOWN/,
    );
    assert.equal(deletedKeys.length - prevDeletedCount, 3); // previous, current, difference
  });

  it('H2: concurrent uploads elect exactly ONE original record and preserve exact counts and comparisonHistory', async () => {
    const stores = makeAtomicStores();
    const storageService = createImageStorageService({ baseDir: tempDir });
    const svc = createLesionService(env, {
      ...stores,
      storageService,
      agentClient: makeGoodAgentClient(),
    });

    const created = await svc.createLesion({ userId: USER_A, name: 'Concurrent Spot' });
    const lesionId = created.lesion.lesionId;

    // Simultaneous uploads to metadata-only lesion
    await Promise.all([
      svc.addImageRecord({ userId: USER_A, lesionId, imageFile: pngFile(TINY_PNG, 'a.png') }),
      svc.addImageRecord({ userId: USER_A, lesionId, imageFile: pngFile(TINY_PNG, 'b.png') }),
      svc.addImageRecord({ userId: USER_A, lesionId, imageFile: pngFile(TINY_PNG, 'c.png') }),
    ]);

    const originals = stores.records.filter((r) => r.lesionId === lesionId && r.isOriginal);
    assert.equal(originals.length, 1);
    assert.equal(stores.records.length, 3);
    assert.equal(stores.lesions[0].recordCount, 3);

    const [rec1, rec2] = stores.records;
    // Concurrent comparisons + concurrent upload
    await Promise.all([
      svc.requestComparison({
        userId: USER_A,
        lesionId,
        previousRecordId: rec1.recordId,
        currentRecordId: rec2.recordId,
        confirmSameLesion: true,
      }),
      svc.requestComparison({
        userId: USER_A,
        lesionId,
        previousRecordId: rec1.recordId,
        currentRecordId: rec2.recordId,
        confirmSameLesion: true,
      }),
      svc.addImageRecord({ userId: USER_A, lesionId, imageFile: pngFile(TINY_PNG, 'd.png') }),
    ]);

    assert.equal(stores.records.length, 4);
    assert.equal(stores.lesions[0].recordCount, 4);
    assert.equal(stores.comparisons.length, 2);
    assert.equal(stores.lesions[0].comparisonHistory.length, 2);
  });

  it('H6: rejects deterministic Python validation failures before saving bytes or DB records, degrades on 503 outage', async () => {
    const stores = makeAtomicStores();
    const storageService = createImageStorageService({ baseDir: tempDir });

    const rejectingClient = createAgentClient({
      baseUrl: 'http://fake-agent',
      fetchImpl: async () =>
        new Response(
          JSON.stringify({ success: false, error: { code: 'CORRUPTED_IMAGE', message: 'Truncated PNG.' } }),
          { status: 400, headers: { 'content-type': 'application/json' } },
        ),
    });
    const svcReject = createLesionService(env, {
      ...stores,
      storageService,
      agentClient: rejectingClient,
    });

    await assert.rejects(
      () => svcReject.createLesion({ userId: USER_A, name: 'Bad', imageFile: pngFile(TRUNCATED_PNG, 'bad.png') }),
      (err) => err instanceof ApiError && err.statusCode === 400 && err.code === 'CORRUPTED_IMAGE',
    );
    assert.equal(stores.lesions.length, 0);
    assert.equal(stores.records.length, 0);

    // Infrastructure 503 degrades gracefully with explicit unvalidated status
    const outageClient = createAgentClient({
      baseUrl: 'http://fake-agent',
      fetchImpl: async () => {
        throw new Error('ECONNREFUSED');
      },
    });
    const svcOutage = createLesionService(env, {
      ...stores,
      storageService,
      agentClient: outageClient,
    });
    const res = await svcOutage.createLesion({ userId: USER_A, name: 'Degraded', imageFile: pngFile() });
    assert.equal(res.imageValidationStatus, 'unvalidated_service_unavailable');
    assert.equal(res.initialRecord.imageValidationStatus, 'unvalidated_service_unavailable');
    assert.ok(res.warnings.some((w) => w.includes('not been fully decoded')));
  });

  it('M4 & M5 & M8 & M9: verifies SHA-256 integrity, Python response contract, chronological order, and wx artifact protection', async () => {
    const stores = makeAtomicStores();
    const storageService = createImageStorageService({ baseDir: tempDir });
    const svc = createLesionService(env, {
      ...stores,
      storageService,
      agentClient: makeGoodAgentClient(),
    });

    const lesion = (await svc.createLesion({ userId: USER_A, name: 'Checks', imageFile: pngFile() })).lesion;
    const rec1 = stores.records[0];
    // Force earlier timestamp for rec1 so ordering checks are deterministic
    rec1.uploadTimestamp = new Date('2026-01-01T00:00:00Z');
    const rec2Res = await svc.addImageRecord({ userId: USER_A, lesionId: lesion.lesionId, imageFile: pngFile() });
    const rec2 = stores.records.find((r) => r.recordId === rec2Res.record.recordId);
    rec2.uploadTimestamp = new Date('2026-01-10T00:00:00Z');

    // M8: Reversed chronological order rejected
    await assert.rejects(
      () =>
        svc.requestComparison({
          userId: USER_A,
          lesionId: lesion.lesionId,
          previousRecordId: rec2.recordId,
          currentRecordId: rec1.recordId,
          confirmSameLesion: true,
        }),
      (err) => err.statusCode === 400 && err.code === 'INVALID_RECORD_ORDER',
    );

    // M5: Mismatched Python response rejected before artifact persistence
    const badContractSvc = createLesionService(env, {
      ...stores,
      storageService,
      agentClient: makeGoodAgentClient({
        async compareLesionImages(args) {
          return {
            comparison_id: 'cmp_wrong_id',
            lesion_id: args.lesionId,
            previous_record_id: args.previousRecord.recordId,
            current_record_id: args.currentRecord.recordId,
            user_confirmed_same_lesion: true,
            reliability: 'reliable',
            alignment: { status: 'succeeded' },
            detected_differences: {},
          };
        },
      }),
    });
    await assert.rejects(
      () =>
        badContractSvc.requestComparison({
          userId: USER_A,
          lesionId: lesion.lesionId,
          previousRecordId: rec1.recordId,
          currentRecordId: rec2.recordId,
          confirmSameLesion: true,
        }),
      (err) => err.code === 'INVALID_COMPARISON_RESPONSE',
    );
    assert.equal(stores.comparisons.length, 0);

    // M5: Invalid reliability value rejected
    const badRelSvc = createLesionService(env, {
      ...stores,
      storageService,
      agentClient: makeGoodAgentClient({
        async compareLesionImages(args) {
          return {
            comparison_id: args.comparisonId,
            lesion_id: args.lesionId,
            previous_record_id: args.previousRecord.recordId,
            current_record_id: args.currentRecord.recordId,
            user_confirmed_same_lesion: true,
            reliability: 'definitely_benign',
            alignment: { status: 'succeeded' },
            detected_differences: {},
          };
        },
      }),
    });
    await assert.rejects(
      () =>
        badRelSvc.requestComparison({
          userId: USER_A,
          lesionId: lesion.lesionId,
          previousRecordId: rec1.recordId,
          currentRecordId: rec2.recordId,
          confirmSameLesion: true,
        }),
      (err) => err.code === 'INVALID_COMPARISON_RESPONSE',
    );

    // M4: Tampered stored file rejected via SHA-256 mismatch before calling Python
    let pythonCalled = false;
    const spySvc = createLesionService(env, {
      ...stores,
      storageService,
      agentClient: makeGoodAgentClient({
        async compareLesionImages() {
          pythonCalled = true;
          throw new Error('Should not be called');
        },
      }),
    });
    const fullPath = path.resolve(tempDir, ...rec2.imageReference.storageKey.split('/'));
    await fs.writeFile(fullPath, Buffer.from('tampered_content'));
    await assert.rejects(
      () =>
        spySvc.requestComparison({
          userId: USER_A,
          lesionId: lesion.lesionId,
          previousRecordId: rec1.recordId,
          currentRecordId: rec2.recordId,
          confirmSameLesion: true,
        }),
      (err) => err.statusCode === 422 && err.code === 'IMAGE_INTEGRITY_FAILED',
    );
    assert.equal(pythonCalled, false);

    // M9: saveComparisonArtifact enforces exclusive write (flag: 'wx')
    await storageService.saveComparisonArtifact({
      userId: USER_A,
      lesionId: lesion.lesionId,
      comparisonId: 'cmp_wx_test',
      artifactName: 'difference',
      pngBuffer: TINY_PNG,
    });
    await assert.rejects(
      () =>
        storageService.saveComparisonArtifact({
          userId: USER_A,
          lesionId: lesion.lesionId,
          comparisonId: 'cmp_wx_test',
          artifactName: 'difference',
          pngBuffer: TINY_PNG,
        }),
      (err) => err.code === 'EEXIST',
    );

    // Equal timestamps are allowed cleanly
    const equalRec = await svc.addImageRecord({ userId: USER_A, lesionId: lesion.lesionId, imageFile: pngFile() });
    const equalDoc = stores.records.find((r) => r.recordId === equalRec.record.recordId);
    equalDoc.uploadTimestamp = new Date(rec1.uploadTimestamp);
    const sameDigest = crypto.createHash('sha256').update(TINY_PNG).digest('hex');
    assert.equal(rec1.imageReference.sha256, sameDigest);
    const eqCmp = await svc.requestComparison({
      userId: USER_A,
      lesionId: lesion.lesionId,
      previousRecordId: rec1.recordId,
      currentRecordId: equalDoc.recordId,
      confirmSameLesion: true,
    });
    assert.equal(eqCmp.reliability, 'reliable');
  });

  it('uses Mongoose returnDocument option instead of deprecated new option on findOneAndUpdate', async () => {
    const stores = makeAtomicStores();
    const seenOptions = [];
    const orig = stores.LesionModel.findOneAndUpdate;
    stores.LesionModel.findOneAndUpdate = async (q, update, opts) => {
      seenOptions.push(opts);
      return orig(q, update, opts);
    };
    const svc = createLesionService(env, {
      ...stores,
      storageService: createImageStorageService({ baseDir: tempDir }),
      agentClient: makeGoodAgentClient(),
    });

    const created = await svc.createLesion({ userId: USER_A, name: 'Mongoose Option Check' });
    const r1 = await svc.addImageRecord({ userId: USER_A, lesionId: created.lesion.lesionId, imageFile: pngFile() });
    const r2 = await svc.addImageRecord({ userId: USER_A, lesionId: created.lesion.lesionId, imageFile: pngFile() });
    await svc.requestComparison({
      userId: USER_A,
      lesionId: created.lesion.lesionId,
      previousRecordId: r1.record.recordId,
      currentRecordId: r2.record.recordId,
      confirmSameLesion: true,
    });

    assert.ok(seenOptions.length >= 4);
    for (const opts of seenOptions) {
      assert.equal('new' in opts, false, 'Must not pass deprecated Mongoose { new } option');
      assert.ok(opts.returnDocument === 'before' || opts.returnDocument === 'after');
    }
    assert.ok(seenOptions.some((o) => o.returnDocument === 'before'));
    assert.ok(seenOptions.some((o) => o.returnDocument === 'after'));
  });

  it('I-06: restores both originalImageReference and uploadTimestamp when addImageRecord rolls back after election', async () => {
    const stores = makeAtomicStores();
    const deletedKeys = [];
    const baseStorage = createImageStorageService({ baseDir: tempDir });
    const spyStorage = {
      ...baseStorage,
      async deleteIfExists(key) {
        deletedKeys.push(key);
        return baseStorage.deleteIfExists(key);
      },
    };
    const svc = createLesionService(env, {
      ...stores,
      storageService: spyStorage,
      agentClient: makeGoodAgentClient(),
    });

    const created = await svc.createLesion({ userId: USER_A, name: 'Rollback Spot' });
    const lesionId = created.lesion.lesionId;
    const originalTimestamp = new Date('2025-01-15T10:30:00.000Z');
    stores.lesions[0].uploadTimestamp = new Date(originalTimestamp);

    // 1. Failure during LesionRecordModel.create after electing first image
    const origRecordCreate = stores.LesionRecordModel.create;
    stores.LesionRecordModel.create = async () => {
      throw new Error('FIRST_RECORD_CREATE_FAIL');
    };
    await assert.rejects(
      () => svc.addImageRecord({ userId: USER_A, lesionId, imageFile: pngFile(TINY_PNG, 'first-fail.png') }),
      /FIRST_RECORD_CREATE_FAIL/,
    );
    assert.equal(stores.lesions[0].originalImageReference, null);
    assert.equal(new Date(stores.lesions[0].uploadTimestamp).toISOString(), originalTimestamp.toISOString());
    assert.equal(stores.lesions[0].recordCount, 0);
    assert.equal(stores.records.length, 0);
    assert.equal(deletedKeys.length, 1);
    assert.equal(await baseStorage.exists(deletedKeys[0]), false);
    stores.LesionRecordModel.create = origRecordCreate;

    // 2. Failure during parent LesionModel $inc update after electing first image
    const origFindAndUpdate = stores.LesionModel.findOneAndUpdate;
    stores.LesionModel.findOneAndUpdate = async (q, update, opts) => {
      if (update.$inc) throw new Error('FIRST_PARENT_UPDATE_FAIL');
      return origFindAndUpdate(q, update, opts);
    };
    await assert.rejects(
      () => svc.addImageRecord({ userId: USER_A, lesionId, imageFile: pngFile(TINY_PNG, 'first-parent-fail.png') }),
      /FIRST_PARENT_UPDATE_FAIL/,
    );
    assert.equal(stores.lesions[0].originalImageReference, null);
    assert.equal(new Date(stores.lesions[0].uploadTimestamp).toISOString(), originalTimestamp.toISOString());
    assert.equal(stores.lesions[0].recordCount, 0);
    assert.equal(stores.records.length, 0);
    assert.equal(deletedKeys.length, 2);
    stores.LesionModel.findOneAndUpdate = origFindAndUpdate;

    // 3. Subsequent successful first-image creation elects original and updates uploadTimestamp
    const firstOk = await svc.addImageRecord({ userId: USER_A, lesionId, imageFile: pngFile(TINY_PNG, 'first-ok.png') });
    assert.equal(firstOk.record.isOriginal, true);
    assert.equal(stores.lesions[0].recordCount, 1);
    assert.ok(stores.lesions[0].originalImageReference);
    const electedStorageKey = stores.lesions[0].originalImageReference.storageKey;
    const electedTimestampIso = new Date(stores.lesions[0].uploadTimestamp).toISOString();
    assert.notEqual(electedTimestampIso, originalTimestamp.toISOString());

    // 4. Subsequent image failure rolls back file/record without disturbing elected original or uploadTimestamp
    stores.LesionRecordModel.create = async () => {
      throw new Error('SECOND_RECORD_CREATE_FAIL');
    };
    await assert.rejects(
      () => svc.addImageRecord({ userId: USER_A, lesionId, imageFile: pngFile(TINY_PNG, 'second-fail.png') }),
      /SECOND_RECORD_CREATE_FAIL/,
    );
    assert.equal(stores.lesions[0].originalImageReference.storageKey, electedStorageKey);
    assert.equal(new Date(stores.lesions[0].uploadTimestamp).toISOString(), electedTimestampIso);
    assert.equal(stores.lesions[0].recordCount, 1);
    assert.equal(stores.records.length, 1);
    assert.equal(deletedKeys.length, 3);
    assert.equal(await baseStorage.exists(deletedKeys[2]), false);
    stores.LesionRecordModel.create = origRecordCreate;
  });
});
