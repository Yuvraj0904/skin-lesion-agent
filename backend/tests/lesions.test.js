import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import { createAgentClient } from '../src/services/agentClient.service.js';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import supertest from 'supertest';
import { createApp } from '../src/app.js';
import { loadEnv } from '../src/config/env.js';
import { AUTH_COOKIE_NAME } from '../src/constants/security.js';
import { Lesion } from '../src/models/lesion.model.js';
import { LesionComparison } from '../src/models/lesionComparison.model.js';
import { LesionRecord } from '../src/models/lesionRecord.model.js';
import { createImageStorageService } from '../src/services/imageStorage.service.js';
import { createLesionService } from '../src/services/lesion.service.js';
import { signAuthToken } from '../src/utils/jwt.js';

const USER_A_ID = '507f1f77bcf86cd799439011';
const USER_B_ID = '507f1f77bcf86cd799439022';

// Minimal valid 1x1 PNG buffer
const TINY_PNG = Buffer.from(
  '89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de0000000c4944415408d763f8cfc000000301010018dd8db00000000049454e44ae426082',
  'hex',
);

const FAKE_TXT_AS_PNG = Buffer.from('not a real png image file at all', 'utf8');

function createTestEnv(storageLocalDir) {
  return loadEnv({
    NODE_ENV: 'test',
    PORT: '5000',
    MONGODB_URI: 'mongodb://localhost:27017/skin_lesion_agent_test',
    JWT_SECRET: 'test_phase5_secret_key_that_is_long_enough',
    FRONTEND_URL: 'http://localhost:5173',
    AGENT_SERVICE_URL: 'http://localhost:8000',
    STORAGE_LOCAL_DIR: storageLocalDir,
    INTERNAL_SERVICE_TOKEN: 'internal-test-token',
    LOG_LEVEL: 'error',
  });
}

function makeQueryChain(rows) {
  let result = rows;
  const chain = {
    sort(spec) {
      if (spec && Array.isArray(result)) {
        const [[field, dir]] = Object.entries(spec);
        result = [...result].sort((a, b) => {
          const av = new Date(a[field] ?? 0).getTime();
          const bv = new Date(b[field] ?? 0).getTime();
          return dir < 0 ? bv - av : av - bv;
        });
      }
      return chain;
    },
    select() {
      return chain;
    },
    lean() {
      return Promise.resolve(result);
    },
    then(onFulfilled, onRejected) {
      return Promise.resolve(result).then(onFulfilled, onRejected);
    },
  };
  return chain;
}

function matchesQuery(doc, query = {}) {
  return Object.entries(query).every(([key, value]) =>
    String(key.split('.').reduce((cur, part) => cur?.[part], doc)) === String(value));
}

function createInMemoryStores() {
  let nextObjCounter = 1;
  const nextObjectId = () => `607f1f77bcf86cd79943${String(nextObjCounter++).padStart(4, '0')}`;

  const lesions = [];
  const records = [];
  const comparisons = [];

  const attachSave = (collection, doc) => {
    doc.save = async function save() {
      this.updatedAt = new Date();
      const idx = collection.findIndex((item) => item._id === this._id);
      if (idx !== -1) collection[idx] = this;
      return this;
    };
    return doc;
  };

  const makeModel = (collection) => ({
    async create(data) {
      const now = new Date();
      const doc = attachSave(collection, {
        _id: nextObjectId(),
        ...structuredClone(data),
        createdAt: now,
        updatedAt: now,
      });
      collection.push(doc);
      return doc;
    },
    findOne(query) {
      const found = collection.find((doc) => matchesQuery(doc, query)) ?? null;
      return makeQueryChain(found);
    },
    find(query) {
      const found = collection.filter((doc) => matchesQuery(doc, query));
      return makeQueryChain(found);
    },
    async findOneAndUpdate(query, update = {}, options = {}) {
      const found = collection.find((doc) => {
        return Object.entries(query).every(([key, value]) => {
          if (value === null) {
            return doc[key] === null || doc[key] === undefined;
          }
          if (key === 'mlPredictions.artifact_sha256') {
            return !(doc.mlPredictions || []).some(p => p.artifact_sha256 === value.$ne);
          }
          if (key.includes('.')) {
            const parts = key.split('.');
            let cur = doc;
            for (const p of parts) cur = cur?.[p];
            return cur === value;
          }
          return String(doc[key]) === String(value);
        });
      });
      if (!found) return null;
      const { save: _saveFn, ...plainBefore } = found;
      const before = structuredClone(plainBefore);
      if (update.$set) {
        for (const [k, v] of Object.entries(update.$set)) {
          found[k] = structuredClone(v);
        }
      }
      if (update.$inc) {
        for (const [k, v] of Object.entries(update.$inc)) {
          found[k] = (found[k] || 0) + v;
        }
      }
      if (update.$max) {
        for (const [k, v] of Object.entries(update.$max)) {
          const curTime = found[k] ? new Date(found[k]).getTime() : -Infinity;
          const nextTime = new Date(v).getTime();
          if (nextTime > curTime) found[k] = v;
        }
      }
      if (update.$push) {
        for (const [k, v] of Object.entries(update.$push)) {
          if (!Array.isArray(found[k])) found[k] = [];
          found[k].push(structuredClone(v));
        }
      }
      found.updatedAt = new Date();
      const returnAfter = options.returnDocument ? options.returnDocument === 'after' : Boolean(options.new);
      return returnAfter ? found : before;
    },
    async deleteOne(query) {
      const idx = collection.findIndex((doc) => matchesQuery(doc, query));
      if (idx === -1) return { deletedCount: 0 };
      collection.splice(idx, 1);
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
    reset() {
      lesions.length = 0;
      records.length = 0;
      comparisons.length = 0;
    },
  };
}

function createMockUserModel() {
  const users = new Map([
    [
      USER_A_ID,
      {
        _id: USER_A_ID,
        name: 'Alice Owner',
        email: 'alice@example.com',
        createdAt: new Date('2026-01-01T00:00:00Z'),
        updatedAt: new Date('2026-01-01T00:00:00Z'),
      },
    ],
    [
      USER_B_ID,
      {
        _id: USER_B_ID,
        name: 'Bob Other',
        email: 'bob@example.com',
        createdAt: new Date('2026-01-01T00:00:00Z'),
        updatedAt: new Date('2026-01-01T00:00:00Z'),
      },
    ],
  ]);
  return {
    findById(id) {
      return makeQueryChain(users.get(String(id)) ?? null);
    },
  };
}

function createMockAgentClient({ comparisonReliability = 'reliable', shouldFail = false } = {}) {
  const compareCalls = [];
  return {
    compareCalls,
    async assessUploadedImage() {
      return {
        imageQuality: {
          overall_status: 'acceptable',
          validation: { width: 256, height: 256 },
        },
        analysisResults: {
          overall_reliability: 'reliable',
        },
        warnings: [],
      };
    },
    async compareLesionImages(args) {
      compareCalls.push(args);
      if (shouldFail) {
        const err = new Error('Comparison engine unavailable.');
        err.statusCode = 503;
        throw err;
      }
      return {
        comparison_id: args.comparisonId,
        lesion_id: args.lesionId,
        previous_record_id: args.previousRecord.recordId,
        current_record_id: args.currentRecord.recordId,
        comparison_timestamp: new Date().toISOString(),
        user_confirmed_same_lesion: true,
        reliability: comparisonReliability,
        reliability_reasons: ['Synthetic test comparison result.'],
        previous_image_quality: { overall_status: 'acceptable' },
        current_image_quality: { overall_status: 'acceptable' },
        alignment: { status: 'succeeded', is_reliable: true, inlier_matches: 24 },
        detected_differences: {
          scale_difference_detected: false,
          resolution_difference_detected: false,
          lighting_difference_detected: false,
          color_difference: { status: 'measured', normalized_difference_mean_delta_e: 2.1 },
          shape_boundary_difference: { status: 'measured', circularity_delta: 0.01 },
          summary_observations: ['Photographic test observation.'],
        },
        unavailable_measurements: [],
        warnings: [],
        limitations: ['Photographic differences do not establish biological change.'],
        artifacts: {
          previous_png_b64: TINY_PNG.toString('base64'),
          current_png_b64: TINY_PNG.toString('base64'),
          aligned_png_b64: TINY_PNG.toString('base64'),
          overlay_png_b64: TINY_PNG.toString('base64'),
          difference_png_b64: TINY_PNG.toString('base64'),
          composite_png_b64: TINY_PNG.toString('base64'),
        },
        disclaimer: 'Educational use only — not a medical diagnosis.',
      };
    },
  };
}

function cookieFor(env, userId) {
  const token = signAuthToken({
    subject: userId,
    jwtSecret: env.jwtSecret,
    expiresInMs: 3600_000,
  });
  return `${AUTH_COOKIE_NAME}=${token}`;
}

describe('Phase 5 — Lesion Record Management, Ownership & Comparison APIs', () => {
  let tempDir;
  let env;
  let stores;
  let storageService;
  let agentClient;
  let app;

  before(async () => {
    tempDir = await fs.mkdtemp(path.join(os.tmpdir(), 'dermaguard-p5-'));
    env = createTestEnv(tempDir);
    stores = createInMemoryStores();
    storageService = createImageStorageService({
      baseDir: tempDir,
      maxUploadBytes: env.maxUploadBytes,
    });
    agentClient = createMockAgentClient();
    const lesionService = createLesionService(env, {
      LesionModel: stores.LesionModel,
      LesionRecordModel: stores.LesionRecordModel,
      LesionComparisonModel: stores.LesionComparisonModel,
      storageService,
      agentClient,
    });

    app = createApp({
      env,
      authDeps: { UserModel: createMockUserModel() },
      lesionDeps: { lesionService },
      rateLimiter: (_req, _res, next) => next(),
    });
  });

  after(async () => {
    if (tempDir) {
      await fs.rm(tempDir, { recursive: true, force: true });
    }
  });

  it('keeps ML results owner-scoped, checks image identity and appends one result per artifact', async () => {
    const isolated = createInMemoryStores();
    const agentClient = createMockAgentClient();
    const lesionService = createLesionService(env, { ...isolated, storageService, agentClient });
    const app = createApp({ env, authDeps: { UserModel: createMockUserModel() },
      lesionDeps: { lesionService }, rateLimiter: (_req, _res, next) => next() });
    const cookie = cookieFor(env, USER_A_ID);
    const created = await supertest(app).post('/api/lesions').set('Cookie', cookie)
      .field('name', 'ML fixture').attach('image', TINY_PNG, { filename: 'x.png', contentType: 'image/png' });
    const { lesion, initialRecord } = created.body.data;
    const path = '/api/lesions/' + lesion.lesionId;
    const url = path + '/records/' + initialRecord.recordId;
    const run = () => supertest(app).post(url + '/predict').set('Cookie', cookie).send({});
    const status = { available: false, version: 'v1', artifact_sha256: 'a'.repeat(64) };
    agentClient.modelStatus = async () => status;
    assert.equal((await supertest(app).get('/api/lesions/ml/status')).status, 401);
    assert.equal((await supertest(app).post(url + '/predict')).status, 401);
    assert.equal((await supertest(app).post(url + '/predict').set('Cookie', cookieFor(env, USER_B_ID))).status, 404);
    assert.equal((await supertest(app).post(url + '/predict').set('Cookie', cookie).send({ raw: {} })).status, 422);
    assert.equal((await run()).status, 503);
    status.available = true;
    assert.equal((await supertest(app).get('/api/lesions/ml/status').set('Cookie', cookie)).body.data.version, 'v1');
    let calls = 0;
    let image = '0'.repeat(64);
    const raw = { ACK: .5, BCC: .1, MEL: .1, NEV: .1, SCC: .1, SEK: .1 };
    agentClient.predictImage = async ({ buffer }) => {
      calls++;
      assert.deepEqual(buffer, TINY_PNG);
      return { ...status, image_sha256: image, raw, calibrated: null, explanation: null, heatmap: null };
    };
    assert.equal((await run()).status, 503);
    image = crypto.createHash('sha256').update(TINY_PNG).digest('hex');
    raw.MEL = .7;
    assert.equal((await run()).status, 503);
    raw.MEL = .1;
    assert.equal((await run()).status, 200);
    assert.equal((await run()).status, 200);
    assert.equal(calls, 3);
    status.artifact_sha256 = 'b'.repeat(64);
    status.version = 'v2';
    assert.equal((await run()).status, 200);
    const details = await supertest(app).get(path).set('Cookie', cookie);
    const saved = details.body.data.records[0].mlPredictions;
    assert.deepEqual(saved.map(p => p.version), ['v1', 'v2']);
    const doc = new LesionRecord({ mlPredictions: saved });
    assert.equal(doc.validateSync()?.errors['mlPredictions.0.raw'], undefined);
    let payload;
    agentClient.generateReportPdf = async ({ reportPayload }) => {
      payload = reportPayload;
      return { buffer: Buffer.from('%PDF-1.4') };
    };
    assert.equal((await supertest(app).post(url + '/report/pdf').set('Cookie', cookie).send({})).status, 200);
    assert.equal(payload.ml_prediction.version, 'v2');
    assert.deepEqual(payload.ml_prediction.raw, raw);
    assert.equal(payload.ml_prediction.heatmap, undefined);
    assert.equal((await supertest(app).post(url + '/report/pdf').set('Cookie', cookie)
      .send({ ml_prediction: saved[0] })).status, 400);
  });

  it('sends internal auth and the original multipart image to ML routes', async () => {
    const calls = [];
    const client = createAgentClient({ baseUrl: 'http://agent', internalServiceToken: 'test-token',
      fetchImpl: async (url, options) => {
        calls.push({ url, options });
        return Response.json({ success: true, data: {} });
      } });
    await client.modelStatus({ userId: USER_A_ID });
    await client.predictImage({ userId: USER_A_ID, buffer: TINY_PNG, mimeType: 'image/png' });
    assert.equal(calls[0].options.method, 'GET');
    assert.equal(calls[0].url, 'http://agent/api/v1/ml/status');
    assert.equal(calls[1].url, 'http://agent/api/v1/ml/predict');
    assert.equal(calls[1].options.headers['X-Internal-Service-Token'], 'test-token');
    assert.deepEqual(Buffer.from(await calls[1].options.body.get('file').arrayBuffer()), TINY_PNG);
  });

  it('defines proper unique and query indexes on Mongoose schemas', () => {
    const lesionIndexes = Lesion.schema.indexes().map((i) => i[0]);
    assert.ok(lesionIndexes.some((idx) => idx.userId === 1 && idx.lesionId === 1));

    const recordIndexes = LesionRecord.schema.indexes().map((i) => i[0]);
    assert.ok(
      recordIndexes.some((idx) => idx.userId === 1 && idx.lesionId === 1 && idx.recordId === 1),
    );

    const cmpIndexes = LesionComparison.schema.indexes().map((i) => i[0]);
    assert.ok(
      cmpIndexes.some((idx) => idx.userId === 1 && idx.lesionId === 1 && idx.comparisonId === 1),
    );
  });

  it('rejects unauthenticated access to all lesion endpoints', async () => {
    const res = await supertest(app).get('/api/lesions');
    assert.equal(res.status, 401);
  });

  it('creates a lesion with initial image, adds follow-up records without overwriting, and retrieves history', async () => {
    const cookieA = cookieFor(env, USER_A_ID);

    const createRes = await supertest(app)
      .post('/api/lesions')
      .set('Cookie', cookieA)
      .field('name', 'Left Forearm Spot')
      .field('description', 'Near wrist')
      .field('notes', 'Baseline indoor daylight')
      .attach('image', TINY_PNG, { filename: 'baseline.png', contentType: 'image/png' });

    assert.equal(createRes.status, 201);
    const { lesion, initialRecord } = createRes.body.data;
    assert.ok(lesion.lesionId.startsWith('les_'));
    assert.equal(lesion.name, 'Left Forearm Spot');
    assert.equal(lesion.recordCount, 1);
    assert.ok(initialRecord.recordId.startsWith('rec_'));
    assert.equal(initialRecord.isOriginal, true);
    // Must not expose raw filesystem paths or storageKey
    assert.equal(initialRecord.image.storageKey, undefined);
    assert.equal(JSON.stringify(createRes.body).includes(tempDir), false);

    // Add a second image record to the same lesion
    const addRes = await supertest(app)
      .post(`/api/lesions/${lesion.lesionId}/records`)
      .set('Cookie', cookieA)
      .field('notes', 'Follow-up week 2')
      .attach('image', TINY_PNG, { filename: 'week2.png', contentType: 'image/png' });

    assert.equal(addRes.status, 201);
    const secondRecord = addRes.body.data.record;
    assert.notEqual(secondRecord.recordId, initialRecord.recordId);
    assert.equal(secondRecord.isOriginal, false);

    // List user lesions
    const listRes = await supertest(app).get('/api/lesions').set('Cookie', cookieA);
    assert.equal(listRes.status, 200);
    assert.equal(listRes.body.data.lesions.length, 1);
    assert.equal(listRes.body.data.lesions[0].recordCount, 2);

    // Retrieve individual lesion details and verify both immutable records exist
    const detailRes = await supertest(app)
      .get(`/api/lesions/${lesion.lesionId}`)
      .set('Cookie', cookieA);
    assert.equal(detailRes.status, 200);
    assert.equal(detailRes.body.data.records.length, 2);

    // Retrieve authorized image bytes
    const imgRes = await supertest(app)
      .get(`/api/lesions/${lesion.lesionId}/records/${initialRecord.recordId}/image`)
      .set('Cookie', cookieA);
    assert.equal(imgRes.status, 200);
    assert.equal(imgRes.headers['content-type'], 'image/png');
    assert.equal(imgRes.headers['cross-origin-resource-policy'], 'cross-origin');
    assert.deepEqual(imgRes.body, TINY_PNG);
  });

  it('enforces strict cross-user ownership and rejects spoofed userId payloads', async () => {
    const cookieA = cookieFor(env, USER_A_ID);
    const cookieB = cookieFor(env, USER_B_ID);

    // Attempting to inject userId in body is rejected by strict validation
    const spoofRes = await supertest(app)
      .post('/api/lesions')
      .set('Cookie', cookieA)
      .send({ name: 'Spoof attempt', userId: USER_B_ID });
    assert.equal(spoofRes.status, 400);

    const lesionA = stores.lesions[0];
    const recordA = stores.records[0];

    // User B sees empty list
    const listB = await supertest(app).get('/api/lesions').set('Cookie', cookieB);
    assert.equal(listB.status, 200);
    assert.equal(listB.body.data.lesions.length, 0);

    // User B cannot retrieve User A's lesion, records, image, or request comparison
    assert.equal(
      (await supertest(app).get(`/api/lesions/${lesionA.lesionId}`).set('Cookie', cookieB)).status,
      404,
    );
    assert.equal(
      (await supertest(app).get(`/api/lesions/${lesionA.lesionId}/records`).set('Cookie', cookieB))
        .status,
      404,
    );
    assert.equal(
      (
        await supertest(app)
          .get(`/api/lesions/${lesionA.lesionId}/records/${recordA.recordId}/image`)
          .set('Cookie', cookieB)
      ).status,
      404,
    );
    assert.equal(
      (
        await supertest(app)
          .post(`/api/lesions/${lesionA.lesionId}/comparisons`)
          .set('Cookie', cookieB)
          .send({
            previousRecordId: stores.records[0].recordId,
            currentRecordId: stores.records[1].recordId,
            confirmSameLesion: true,
          })
      ).status,
      404,
    );
  });

  it('rejects invalid lesion IDs, spoofed file formats, and missing image files safely', async () => {
    const cookieA = cookieFor(env, USER_A_ID);

    const badIdRes = await supertest(app).get('/api/lesions/bad$id!').set('Cookie', cookieA);
    assert.equal(badIdRes.status, 400);

    const badFileRes = await supertest(app)
      .post('/api/lesions')
      .set('Cookie', cookieA)
      .field('name', 'Fake PNG')
      .attach('image', FAKE_TXT_AS_PNG, { filename: 'fake.png', contentType: 'image/png' });
    assert.equal(badFileRes.status, 422);

    // Path traversal key rejected in storage service
    await assert.rejects(
      () => storageService.readImageBuffer('../../etc/passwd'),
      (err) => err.statusCode === 403,
    );

    // Missing image reference handled safely with 404
    const lesionA = stores.lesions[0];
    const deletedRec = await stores.LesionRecordModel.create({
      userId: USER_A_ID,
      lesionId: lesionA.lesionId,
      lesionRef: lesionA._id,
      recordId: 'rec_missing_file_01',
      imageReference: {
        storageKey: `originals/${USER_A_ID}/${lesionA.lesionId}/nonexistent.png`,
        sha256: 'a'.repeat(64),
        mimeType: 'image/png',
        fileSizeBytes: 100,
        originalFilename: 'gone.png',
      },
      uploadTimestamp: new Date(),
      notes: '',
      isOriginal: false,
    });

    const missingImgRes = await supertest(app)
      .get(`/api/lesions/${lesionA.lesionId}/records/${deletedRec.recordId}/image`)
      .set('Cookie', cookieA);
    assert.equal(missingImgRes.status, 404);
    assert.equal(missingImgRes.body.error.code, 'IMAGE_NOT_FOUND');

    const recordsRes = await supertest(app)
      .get(`/api/lesions/${lesionA.lesionId}/records`)
      .set('Cookie', cookieA);
    const missingEntry = recordsRes.body.data.records.find(
      (r) => r.recordId === deletedRec.recordId,
    );
    assert.equal(missingEntry.image.imageAvailable, false);
  });

  it('requires explicit confirmation, blocks duplicate or cross-lesion records, and persists comparisons + artifacts', async () => {
    const cookieA = cookieFor(env, USER_A_ID);
    const cookieB = cookieFor(env, USER_B_ID);
    const lesionA = stores.lesions[0];
    const rec1 = stores.records[0];
    const rec2 = stores.records[1];

    // Create a second lesion belonging to User A
    const lesion2Res = await supertest(app)
      .post('/api/lesions')
      .set('Cookie', cookieA)
      .field('name', 'Right Shoulder Spot')
      .attach('image', TINY_PNG, { filename: 'shoulder.png', contentType: 'image/png' });
    const otherLesionRecord = lesion2Res.body.data.initialRecord;

    // Without confirmSameLesion: true -> rejected with 400
    const noConfirmRes = await supertest(app)
      .post(`/api/lesions/${lesionA.lesionId}/comparisons`)
      .set('Cookie', cookieA)
      .send({
        previousRecordId: rec1.recordId,
        currentRecordId: rec2.recordId,
        confirmSameLesion: false,
      });
    assert.equal(noConfirmRes.status, 400);
    assert.equal(noConfirmRes.body.error.code, 'SAME_LESION_CONFIRMATION_REQUIRED');
    assert.equal(agentClient.compareCalls.length, 0);

    // Duplicate record selection -> rejected
    const dupRes = await supertest(app)
      .post(`/api/lesions/${lesionA.lesionId}/comparisons`)
      .set('Cookie', cookieA)
      .send({
        previousRecordId: rec1.recordId,
        currentRecordId: rec1.recordId,
        confirmSameLesion: true,
      });
    assert.equal(dupRes.status, 400);

    // Cross-lesion record selection -> rejected with 404
    const crossLesionRes = await supertest(app)
      .post(`/api/lesions/${lesionA.lesionId}/comparisons`)
      .set('Cookie', cookieA)
      .send({
        previousRecordId: rec1.recordId,
        currentRecordId: otherLesionRecord.recordId,
        confirmSameLesion: true,
      });
    assert.equal(crossLesionRes.status, 404);
    assert.equal(agentClient.compareCalls.length, 0);

    // Valid confirmed comparison succeeds and persists history + artifacts
    const cmpRes = await supertest(app)
      .post(`/api/lesions/${lesionA.lesionId}/comparisons`)
      .set('Cookie', cookieA)
      .send({
        previousRecordId: rec1.recordId,
        currentRecordId: rec2.recordId,
        confirmSameLesion: true,
      });
    assert.equal(cmpRes.status, 201);
    const cmp = cmpRes.body.data.comparison;
    assert.equal(cmp.reliability, 'reliable');
    assert.equal(cmp.userConfirmedSameLesion, true);
    assert.ok(cmp.artifacts.difference.includes('/artifacts/difference'));

    // Retrieve comparison record
    const getCmpRes = await supertest(app)
      .get(`/api/lesions/${lesionA.lesionId}/comparisons/${cmp.comparisonId}`)
      .set('Cookie', cookieA);
    assert.equal(getCmpRes.status, 200);
    assert.equal(getCmpRes.body.data.comparison.comparisonId, cmp.comparisonId);

    // Owner can fetch visualization artifact; other user cannot
    const artRes = await supertest(app)
      .get(`/api/lesions/${lesionA.lesionId}/comparisons/${cmp.comparisonId}/artifacts/difference`)
      .set('Cookie', cookieA);
    assert.equal(artRes.status, 200);
    assert.equal(artRes.headers['content-type'], 'image/png');
    assert.deepEqual(artRes.body, TINY_PNG);

    const artOtherUser = await supertest(app)
      .get(`/api/lesions/${lesionA.lesionId}/comparisons/${cmp.comparisonId}/artifacts/difference`)
      .set('Cookie', cookieB);
    assert.equal(artOtherUser.status, 404);

    // Comparison history persisted on lesion document
    const updatedLesionRes = await supertest(app)
      .get(`/api/lesions/${lesionA.lesionId}`)
      .set('Cookie', cookieA);
    assert.equal(updatedLesionRes.body.data.comparisons.length, 1);
    assert.equal(updatedLesionRes.body.data.lesion.comparisonCount, 1);
  });
});

it('suppresses unsupported score text while preserving verified history', async () => {
  const { savedPredictions } = await import('../src/services/prediction.js');
  const sha256 = 'a'.repeat(64);
  const prediction = { version: 'test', artifact_sha256: 'b'.repeat(64), image_sha256: sha256,
    raw: { ACK: .5, BCC: .1, MEL: .1, NEV: .1, SCC: .1, SEK: .1 }, calibrated: null, heatmap: null };
  const read = explanation => savedPredictions({ imageReference: { sha256 },
    mlPredictions: [{ ...prediction, explanation }] })[0];
  const lead = 'The highest raw model score is ACK (50.00%). These scores do not establish a diagnosis.';
  assert.equal(read(lead).explanation, lead);
  assert.equal(read(lead.replace('50.00', '99.00')).explanation, null);
  assert.deepEqual(read('unsupported').raw, prediction.raw);
});
