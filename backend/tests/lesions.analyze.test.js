import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import supertest from 'supertest';
import { createApp } from '../src/app.js';
import { loadEnv } from '../src/config/env.js';
import { AUTH_COOKIE_NAME } from '../src/constants/security.js';
import {
  createAnalysisRateLimiter,
  createStrictRateLimiter,
} from '../src/middleware/rateLimiter.js';
import {
  MAX_CONTEXT_JSON_BYTES,
  MAX_HISTORY_JSON_BYTES,
  MAX_HISTORY_RECORDS_COUNT,
  createAgentClient,
} from '../src/services/agentClient.service.js';
import { createImageStorageService } from '../src/services/imageStorage.service.js';
import { createLesionService } from '../src/services/lesion.service.js';
import { ApiError } from '../src/utils/ApiError.js';
import { signAuthToken } from '../src/utils/jwt.js';

const USER_A_ID = '507f1f77bcf86cd799439011';
const USER_B_ID = '507f1f77bcf86cd799439022';

const TINY_PNG = Buffer.from(
  '89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de0000000c4944415408d763f8cfc000000301010018dd8db00000000049454e44ae426082',
  'hex',
);

function createTestEnv(storageLocalDir) {
  return loadEnv({
    NODE_ENV: 'test',
    PORT: '5000',
    MONGODB_URI: 'mongodb://localhost:27017/skin_lesion_agent_test',
    JWT_SECRET: 'test_h3_analyze_secret_key_long_enough',
    FRONTEND_URL: 'http://localhost:5173',
    AGENT_SERVICE_URL: 'http://localhost:8000',
    STORAGE_LOCAL_DIR: storageLocalDir,
    INTERNAL_SERVICE_TOKEN: 'internal-h3-test-token',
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

function createInMemoryStores() {
  let seq = 1;
  const oid = () => `807f1f77bcf86cd79943${String(seq++).padStart(4, '0')}`;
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
    findOne(query) {
      return makeQueryChain(col.find((doc) => matchesQuery(doc, query)) ?? null);
    },
    find(query) {
      return makeQueryChain(col.filter((doc) => matchesQuery(doc, query)));
    },
    async findOneAndUpdate(query, update = {}, options = {}) {
      const doc = col.find((d) => matchesQuery(d, query));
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
      const returnAfter = options.returnDocument ? options.returnDocument === 'after' : Boolean(options.new);
      return returnAfter ? doc : before;
    },
    async deleteOne(query) {
      const idx = col.findIndex((d) => matchesQuery(d, query));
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

function makeAgentAnalyzePayload({ lesionId, previousRecordId, currentRecordId, reliability = 'reliable' }) {
  return {
    request_id: 'req_test_001',
    completion_status: 'completed',
    agent_summary: 'Educational computational summary completed without diagnostic claims.',
    prompt_version: '1.1.0',
    tools_selected: [
      'image_quality_tool',
      'historical_record_retrieval_tool',
      'lesion_image_comparison_tool',
      'safety_validation_tool',
      'report_generation_tool',
    ],
    tools_executed: [
      'image_quality_tool',
      'historical_record_retrieval_tool',
      'lesion_image_comparison_tool',
      'safety_validation_tool',
      'report_generation_tool',
    ],
    tool_execution_history: [
      { tool_name: 'image_quality_tool', status: 'succeeded', duration_ms: 12.4, error_code: null, message: null },
    ],
    image_quality: { overall_status: 'acceptable' },
    image_preprocessing: null,
    visual_features: { overall_reliability: 'experimental_computed' },
    historical_records: {
      status: 'available',
      records: [
        {
          record_id: previousRecordId,
          recorded_at: '2026-01-01T10:00:00.000Z',
          summary: 'Original baseline photograph.',
          image_sha256: null,
          quality_status: 'acceptable',
          lesion_id: lesionId,
          image_available: true,
        },
      ],
      message: `Retrieved 1 authorized historical record(s) for lesion '${lesionId}'.`,
      source: 'backend_http_payload',
      lesion_id: lesionId,
      rejected_count: 0,
    },
    lesion_comparison: {
      status: 'available',
      method: 'orb_ransac_homography_v1',
      reference_source: 'longitudinal_same_lesion',
      matches: [],
      limitations: ['Photographic differences do NOT confirm biological change.'],
      message: `Longitudinal photographic comparison completed with reliability '${reliability}'.`,
      reliability,
      comparison_id: 'cmp_agent_1',
      lesion_id: lesionId,
      previous_record_id: previousRecordId,
      current_record_id: currentRecordId,
      longitudinal_details: { alignment: { status: 'succeeded', inlier_matches: 22 } },
    },
    safety_validation: {
      passed: true,
      warnings: [],
      rejected_claims: [],
      missing_information: [],
      validation_details: { image_quality_performed: true },
    },
    final_report: {
      report_version: '1.0.0',
      generated_deterministically: true,
      educational_summary: 'Educational computational summary completed without diagnostic claims.',
      image_quality_status: 'acceptable',
      preprocessing_performed: false,
      feature_analysis_status: 'reliable',
      computational_findings: {},
      historical_comparison: {
        status: 'available',
        records: [],
        message: 'Retrieved history',
        source: 'backend_http_payload',
        lesion_id: lesionId,
        rejected_count: 0,
      },
      reference_comparison: null,
      unavailable_or_failed_items: [],
      limitations: ['Experimental only.'],
      recommended_next_step: 'Consult a dermatologist for any concern.',
      disclaimer: 'Educational only — NOT a medical diagnosis.',
    },
    missing_information: [],
    warnings: [],
    iterations: 3,
    disclaimer: 'Educational only — NOT a medical diagnosis.',
  };
}

function makeAuthDeps(env) {
  const now = new Date('2026-01-01T00:00:00.000Z');
  const users = new Map([
    [USER_A_ID, { _id: USER_A_ID, name: 'Alice', email: 'alice@example.com', createdAt: now, updatedAt: now }],
    [USER_B_ID, { _id: USER_B_ID, name: 'Bob', email: 'bob@example.com', createdAt: now, updatedAt: now }],
  ]);
  const cookieA = `${AUTH_COOKIE_NAME}=${signAuthToken({
    subject: USER_A_ID,
    jwtSecret: env.jwtSecret,
    expiresInMs: env.cookie.maxAgeMs,
  })}`;
  const cookieB = `${AUTH_COOKIE_NAME}=${signAuthToken({
    subject: USER_B_ID,
    jwtSecret: env.jwtSecret,
    expiresInMs: env.cookie.maxAgeMs,
  })}`;
  return {
    cookieA,
    cookieB,
    authDeps: {
      UserModel: {
        findById(id) {
          const user = users.get(String(id)) ?? null;
          return {
            select() {
              return { lean: () => Promise.resolve(user) };
            },
          };
        },
      },
    },
  };
}

async function seedLesionWithRecords({ storageService, stores, userId, name, timestamps }) {
  const service = createLesionService(createTestEnv(storageService.baseDir), {
    ...stores,
    storageService,
    agentClient: {
      async assessUploadedImage() {
        return {
          imageQuality: { overall_status: 'acceptable', validation: { width: 64, height: 64 } },
          analysisResults: { overall_reliability: 'reliable' },
          warnings: [],
          imageValidationStatus: 'validated',
        };
      },
    },
  });

  const created = await service.createLesion({
    userId,
    name,
    description: 'Test lesion',
    notes: 'Baseline note',
    imageFile: { buffer: TINY_PNG, originalname: 'baseline.png', mimetype: 'image/png' },
  });
  const lesionId = created.lesion.lesionId;
  const rec1Id = created.initialRecord.recordId;

  const added = await service.addImageRecord({
    userId,
    lesionId,
    notes: 'Follow-up note',
    imageFile: { buffer: TINY_PNG, originalname: 'followup.png', mimetype: 'image/png' },
  });
  const rec2Id = added.record.recordId;

  if (timestamps?.length === 2) {
    const r1 = stores.records.find((r) => r.recordId === rec1Id);
    const r2 = stores.records.find((r) => r.recordId === rec2Id);
    r1.uploadTimestamp = new Date(timestamps[0]);
    r2.uploadTimestamp = new Date(timestamps[1]);
  }

  return { lesionId, rec1Id, rec2Id };
}

describe('POST /api/lesions/:lesionId/records/:currentRecordId/analyze', () => {
  let tmpDir;
  let env;
  let storageService;
  let stores;
  let analyzeCalls;
  let nextAnalyzeBehavior;
  let app;
  let auth;

  before(async () => {
    tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'dermaguard-h3-route-'));
    env = createTestEnv(tmpDir);
    storageService = createImageStorageService({ baseDir: tmpDir });
    stores = createInMemoryStores();
    analyzeCalls = [];
    nextAnalyzeBehavior = (args) =>
      makeAgentAnalyzePayload({
        lesionId: args.context.lesion_id,
        previousRecordId: args.context.previous_record_id,
        currentRecordId: args.context.current_record_id,
      });

    const mockAgentClient = {
      async assessUploadedImage() {
        return {
          imageQuality: { overall_status: 'acceptable', validation: { width: 64, height: 64 } },
          analysisResults: { overall_reliability: 'reliable' },
          warnings: [],
          imageValidationStatus: 'validated',
        };
      },
      async compareLesionImages() {
        throw new Error('Direct comparison endpoint must not be called by /analyze');
      },
      async analyzeWithAgent(args) {
        analyzeCalls.push(args);
        return nextAnalyzeBehavior(args);
      },
    };

    const lesionService = createLesionService(env, {
      ...stores,
      storageService,
      agentClient: mockAgentClient,
    });
    auth = makeAuthDeps(env);
    app = createApp({
      env,
      rateLimiter: (_req, _res, next) => next(),
      authDeps: auth.authDeps,
      lesionDeps: {
        lesionService,
        analysisRateLimiter: (_req, _res, next) => next(),
      },
    });
  });

  after(async () => {
    await fs.rm(tmpDir, { recursive: true, force: true });
  });

  it('rejects unauthenticated requests with 401', async () => {
    const res = await supertest(app)
      .post('/api/lesions/les_any/records/rec_curr/analyze')
      .send({ previousRecordId: 'rec_prev', confirmSameLesion: true });
    assert.equal(res.status, 401);
    assert.equal(analyzeCalls.length, 0);
  });

  it('allows authenticated user to analyze their own lesion and forwards correct images, userId, and trusted history', async () => {
    analyzeCalls.length = 0;
    const { lesionId, rec1Id, rec2Id } = await seedLesionWithRecords({
      storageService,
      stores,
      userId: USER_A_ID,
      name: 'User A Forearm',
      timestamps: ['2026-01-01T10:00:00.000Z', '2026-02-01T10:00:00.000Z'],
    });

    const res = await supertest(app)
      .post(`/api/lesions/${lesionId}/records/${rec2Id}/analyze`)
      .set('Cookie', auth.cookieA)
      .send({ previousRecordId: rec1Id, confirmSameLesion: true });

    assert.equal(res.status, 200);
    assert.equal(res.body.success, true);
    assert.equal(res.body.data.analysis.lesionId, lesionId);
    assert.equal(res.body.data.analysis.previousRecordId, rec1Id);
    assert.equal(res.body.data.analysis.currentRecordId, rec2Id);
    assert.equal(res.body.data.analysis.userConfirmedSameLesion, true);
    assert.equal(res.body.data.analysis.historicalRecords.source, 'authorized_lesion_history');
    assert.equal(res.body.data.analysis.lesionComparison.status, 'available');

    // Internal URLs/storage keys/tokens must never leak to browser
    const serialized = JSON.stringify(res.body);
    assert.ok(!serialized.includes('storageKey'));
    assert.ok(!serialized.includes('originals/'));
    assert.ok(!serialized.includes('internal-h3-test-token'));
    assert.ok(!serialized.includes('localhost:8000'));
    assert.ok(!serialized.includes('backend_http_payload'));

    // Verify exact arguments passed to agentClient.analyzeWithAgent()
    assert.equal(analyzeCalls.length, 1);
    const call = analyzeCalls[0];
    assert.equal(call.userId, USER_A_ID);
    assert.deepEqual(call.fileBuffer, TINY_PNG);
    assert.deepEqual(call.previousFile.buffer, TINY_PNG);
    assert.equal(call.context.lesion_id, lesionId);
    assert.equal(call.context.previous_record_id, rec1Id);
    assert.equal(call.context.current_record_id, rec2Id);
    assert.equal(call.context.previous_lesion_id, lesionId);
    assert.equal(call.context.current_lesion_id, lesionId);
    assert.equal(call.context.user_confirmed_same_lesion, true);
    assert.equal(call.context.compare_with_history, true);
    assert.ok(Array.isArray(call.historyRecords));
    assert.equal(call.historyRecords.length, 2);
    assert.ok(call.historyRecords.every((h) => h.user_id === USER_A_ID && h.lesion_id === lesionId));
    assert.ok(call.historyRecords.every((h) => !('storageKey' in h)));
  });

  it('rejects cross-user lesion access with 404', async () => {
    analyzeCalls.length = 0;
    const { lesionId, rec1Id, rec2Id } = await seedLesionWithRecords({
      storageService,
      stores,
      userId: USER_A_ID,
      name: 'Private Lesion A',
      timestamps: ['2026-01-01T10:00:00.000Z', '2026-02-01T10:00:00.000Z'],
    });

    const res = await supertest(app)
      .post(`/api/lesions/${lesionId}/records/${rec2Id}/analyze`)
      .set('Cookie', auth.cookieB)
      .send({ previousRecordId: rec1Id, confirmSameLesion: true });

    assert.equal(res.status, 404);
    assert.equal(res.body.error.code, 'LESION_NOT_FOUND');
    assert.equal(analyzeCalls.length, 0);
  });

  it('rejects cross-user record IDs supplied against own lesion with 404', async () => {
    analyzeCalls.length = 0;
    const lesionA = await seedLesionWithRecords({
      storageService,
      stores,
      userId: USER_A_ID,
      name: 'Lesion A',
      timestamps: ['2026-01-01T10:00:00.000Z', '2026-02-01T10:00:00.000Z'],
    });
    const lesionB = await seedLesionWithRecords({
      storageService,
      stores,
      userId: USER_B_ID,
      name: 'Lesion B',
      timestamps: ['2026-01-01T10:00:00.000Z', '2026-02-01T10:00:00.000Z'],
    });

    const res = await supertest(app)
      .post(`/api/lesions/${lesionB.lesionId}/records/${lesionB.rec2Id}/analyze`)
      .set('Cookie', auth.cookieB)
      .send({ previousRecordId: lesionA.rec1Id, confirmSameLesion: true });

    assert.equal(res.status, 404);
    assert.equal(res.body.error.code, 'RECORD_NOT_FOUND');
    assert.equal(analyzeCalls.length, 0);
  });

  it('rejects browser-supplied history_records, userId, storage keys, or URLs with 400', async () => {
    analyzeCalls.length = 0;
    const { lesionId, rec1Id, rec2Id } = await seedLesionWithRecords({
      storageService,
      stores,
      userId: USER_A_ID,
      name: 'Tamper Attempt Lesion',
      timestamps: ['2026-01-01T10:00:00.000Z', '2026-02-01T10:00:00.000Z'],
    });

    const payloads = [
      { previousRecordId: rec1Id, confirmSameLesion: true, history_records: [{ record_id: 'fake' }] },
      { previousRecordId: rec1Id, confirmSameLesion: true, historyRecords: [] },
      { previousRecordId: rec1Id, confirmSameLesion: true, userId: USER_B_ID },
      { previousRecordId: rec1Id, confirmSameLesion: true, storageKey: '../secret.png' },
      { previousRecordId: rec1Id, confirmSameLesion: true, imageUrl: 'http://evil.example/img.png' },
    ];

    for (const payload of payloads) {
      const res = await supertest(app)
        .post(`/api/lesions/${lesionId}/records/${rec2Id}/analyze`)
        .set('Cookie', auth.cookieA)
        .send(payload);
      assert.equal(res.status, 400);
    }
    assert.equal(analyzeCalls.length, 0);
  });

  it('rejects missing or false confirmSameLesion with 400', async () => {
    analyzeCalls.length = 0;
    const { lesionId, rec1Id, rec2Id } = await seedLesionWithRecords({
      storageService,
      stores,
      userId: USER_A_ID,
      name: 'Confirmation Gate Lesion',
      timestamps: ['2026-01-01T10:00:00.000Z', '2026-02-01T10:00:00.000Z'],
    });

    const missing = await supertest(app)
      .post(`/api/lesions/${lesionId}/records/${rec2Id}/analyze`)
      .set('Cookie', auth.cookieA)
      .send({ previousRecordId: rec1Id });
    assert.equal(missing.status, 400);

    const declined = await supertest(app)
      .post(`/api/lesions/${lesionId}/records/${rec2Id}/analyze`)
      .set('Cookie', auth.cookieA)
      .send({ previousRecordId: rec1Id, confirmSameLesion: false });
    assert.equal(declined.status, 400);
    assert.equal(declined.body.error.code, 'SAME_LESION_CONFIRMATION_REQUIRED');
    assert.equal(analyzeCalls.length, 0);
  });

  it('rejects reversed record chronology with 400 INVALID_RECORD_ORDER', async () => {
    analyzeCalls.length = 0;
    const { lesionId, rec1Id, rec2Id } = await seedLesionWithRecords({
      storageService,
      stores,
      userId: USER_A_ID,
      name: 'Chronology Lesion',
      timestamps: ['2026-01-01T10:00:00.000Z', '2026-03-01T10:00:00.000Z'],
    });

    const res = await supertest(app)
      .post(`/api/lesions/${lesionId}/records/${rec1Id}/analyze`)
      .set('Cookie', auth.cookieA)
      .send({ previousRecordId: rec2Id, confirmSameLesion: true });

    assert.equal(res.status, 400);
    assert.equal(res.body.error.code, 'INVALID_RECORD_ORDER');
    assert.equal(analyzeCalls.length, 0);
  });

  it('handles missing stored image safely with 404 IMAGE_NOT_FOUND', async () => {
    analyzeCalls.length = 0;
    const { lesionId, rec1Id, rec2Id } = await seedLesionWithRecords({
      storageService,
      stores,
      userId: USER_A_ID,
      name: 'Missing Image Lesion',
      timestamps: ['2026-01-01T10:00:00.000Z', '2026-02-01T10:00:00.000Z'],
    });

    const prevRec = stores.records.find((r) => r.recordId === rec1Id);
    await storageService.deleteIfExists(prevRec.imageReference.storageKey);

    const res = await supertest(app)
      .post(`/api/lesions/${lesionId}/records/${rec2Id}/analyze`)
      .set('Cookie', auth.cookieA)
      .send({ previousRecordId: rec1Id, confirmSameLesion: true });

    assert.equal(res.status, 404);
    assert.equal(res.body.error.code, 'IMAGE_NOT_FOUND');
    assert.equal(analyzeCalls.length, 0);
  });

  it('propagates Python service failures safely without leaking internals', async () => {
    const { lesionId, rec1Id, rec2Id } = await seedLesionWithRecords({
      storageService,
      stores,
      userId: USER_A_ID,
      name: 'Failure Propagation Lesion',
      timestamps: ['2026-01-01T10:00:00.000Z', '2026-02-01T10:00:00.000Z'],
    });

    nextAnalyzeBehavior = () => {
      throw new ApiError({
        statusCode: 503,
        code: 'AGENT_SERVICE_UNAVAILABLE',
        message: 'The image analysis service is currently unavailable.',
      });
    };

    const res = await supertest(app)
      .post(`/api/lesions/${lesionId}/records/${rec2Id}/analyze`)
      .set('Cookie', auth.cookieA)
      .send({ previousRecordId: rec1Id, confirmSameLesion: true });

    assert.equal(res.status, 503);
    assert.equal(res.body.error.code, 'AGENT_SERVICE_UNAVAILABLE');
  });

  it('maps internal Python 401 auth errors to 503 AGENT_SERVICE_AUTH_FAILED in agentClient', async () => {
    const client = createAgentClient({
      baseUrl: 'http://internal-python.invalid',
      internalServiceToken: 'wrong-token',
      fetchImpl: async () =>
        new Response(
          JSON.stringify({
            success: false,
            error: { code: 'UNAUTHORIZED', message: 'Valid internal service authentication is required.' },
          }),
          { status: 401, headers: { 'content-type': 'application/json' } },
        ),
    });

    await assert.rejects(
      () =>
        client.analyzeWithAgent({
          userId: USER_A_ID,
          fileBuffer: TINY_PNG,
          filename: 'curr.png',
          mimeType: 'image/png',
        }),
      (err) => {
        assert.equal(err.statusCode, 503);
        assert.equal(err.code, 'AGENT_SERVICE_AUTH_FAILED');
        return true;
      },
    );
  });

  it('rejects malformed Python /agent/analyze response contracts safely with 503', async () => {
    const { lesionId, rec1Id, rec2Id } = await seedLesionWithRecords({
      storageService,
      stores,
      userId: USER_A_ID,
      name: 'Malformed Response Lesion',
      timestamps: ['2026-01-01T10:00:00.000Z', '2026-02-01T10:00:00.000Z'],
    });

    nextAnalyzeBehavior = (args) => ({
      ...makeAgentAnalyzePayload({
        lesionId: 'les_WRONG_ID',
        previousRecordId: args.context.previous_record_id,
        currentRecordId: args.context.current_record_id,
      }),
    });

    const res = await supertest(app)
      .post(`/api/lesions/${lesionId}/records/${rec2Id}/analyze`)
      .set('Cookie', auth.cookieA)
      .send({ previousRecordId: rec1Id, confirmSameLesion: true });

    assert.equal(res.status, 503);
    assert.equal(res.body.error.code, 'INVALID_AGENT_RESPONSE');
  });

  it('M-New-1: enforces strict response contract (required IDs, unexpected keys, oversized fields, sanitization)', async () => {
    const { lesionId, rec1Id, rec2Id } = await seedLesionWithRecords({
      storageService,
      stores,
      userId: USER_A_ID,
      name: 'Strict Contract Lesion',
      timestamps: ['2026-01-01T10:00:00.000Z', '2026-02-01T10:00:00.000Z'],
    });

    const base = (args) =>
      makeAgentAnalyzePayload({
        lesionId: args.context.lesion_id,
        previousRecordId: args.context.previous_record_id,
        currentRecordId: args.context.current_record_id,
      });

    const invalidCases = [
      (args) => {
        const p = base(args);
        delete p.lesion_comparison.lesion_id;
        return p;
      },
      (args) => {
        const p = base(args);
        p.lesion_comparison.previous_record_id = null;
        return p;
      },
      (args) => {
        const p = base(args);
        p.lesion_comparison.current_record_id = '';
        return p;
      },
      (args) => {
        const p = base(args);
        p.historical_records.lesion_id = null;
        return p;
      },
      (args) => {
        const p = base(args);
        p.lesion_comparison.previous_record_id = 'rec_WRONG';
        return p;
      },
      (args) => {
        const p = base(args);
        p.unexpected_top_level = 'boom';
        return p;
      },
      (args) => {
        const p = base(args);
        p.final_report.unexpected_nested = { secret: 'nope' };
        return p;
      },
      (args) => {
        const p = base(args);
        p.agent_summary = 'x'.repeat(8001);
        return p;
      },
      (args) => {
        const p = base(args);
        p.warnings = Array.from({ length: 101 }, () => 'w');
        return p;
      },
      (args) => {
        const p = base(args);
        p.final_report.computational_findings = { bad_key: {} };
        return p;
      },
    ];

    for (const mutate of invalidCases) {
      nextAnalyzeBehavior = mutate;
      const res = await supertest(app)
        .post(`/api/lesions/${lesionId}/records/${rec2Id}/analyze`)
        .set('Cookie', auth.cookieA)
        .send({ previousRecordId: rec1Id, confirmSameLesion: true });
      assert.equal(res.status, 503);
      assert.equal(res.body.error.code, 'INVALID_AGENT_RESPONSE');
    }

    // Valid complete response with nested sensitive keys inside image_quality/longitudinal_details is sanitized
    nextAnalyzeBehavior = (args) => {
      const p = base(args);
      p.image_quality = { overall_status: 'acceptable', storageKey: 'originals/secret.png' };
      p.lesion_comparison.longitudinal_details = {
        alignment: { status: 'succeeded', inlier_matches: 20 },
        previous_user_id: USER_A_ID,
      };
      return p;
    };
    const okRes = await supertest(app)
      .post(`/api/lesions/${lesionId}/records/${rec2Id}/analyze`)
      .set('Cookie', auth.cookieA)
      .send({ previousRecordId: rec1Id, confirmSameLesion: true });
    assert.equal(okRes.status, 200);
    assert.ok(!JSON.stringify(okRes.body).includes('originals/secret.png'));
    assert.ok(!JSON.stringify(okRes.body).includes('previous_user_id'));
  });

  it('M-New-2: enforces UTF-8 metadata bounds, history count, and selected-record preservation', async () => {
    let fetchCalled = false;
    const client = createAgentClient({
      baseUrl: 'http://internal-python.invalid',
      internalServiceToken: 'tok',
      fetchImpl: async () => {
        fetchCalled = true;
        return new Response(JSON.stringify({ success: true, data: {} }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        });
      },
    });

    // Context just below and above 4096 UTF-8 bytes (using 4-byte emoji chars!)
    const padPrefixLen = Buffer.byteLength(JSON.stringify({ note: '' }), 'utf8');
    const exactFitAscii = 'a'.repeat(MAX_CONTEXT_JSON_BYTES - padPrefixLen);
    await client.analyzeWithAgent({
      userId: USER_A_ID,
      fileBuffer: TINY_PNG,
      filename: 'c.png',
      mimeType: 'image/png',
      context: { note: exactFitAscii },
    });
    assert.equal(fetchCalled, true);

    fetchCalled = false;
    // 1100 4-byte emojis = 1100 JS chars, > 4400 UTF-8 bytes (> 4096 bytes!)
    await assert.rejects(
      () =>
        client.analyzeWithAgent({
          userId: USER_A_ID,
          fileBuffer: TINY_PNG,
          filename: 'c.png',
          mimeType: 'image/png',
          context: { note: '😀'.repeat(1100) },
        }),
      (err) => err.statusCode === 400 && err.code === 'INVALID_ANALYSIS_CONTEXT',
    );
    assert.equal(fetchCalled, false);

    // > 50 history records rejected
    const mkHist = (i, summary = 'ok') => ({
      user_id: USER_A_ID,
      lesion_id: 'les_1',
      record_id: `rec_${i}`,
      recorded_at: '2026-01-01T00:00:00.000Z',
      summary,
      image_sha256: null,
      quality_status: 'acceptable',
      image_available: true,
    });
    await assert.rejects(
      () =>
        client.analyzeWithAgent({
          userId: USER_A_ID,
          fileBuffer: TINY_PNG,
          filename: 'c.png',
          mimeType: 'image/png',
          historyRecords: Array.from({ length: MAX_HISTORY_RECORDS_COUNT + 1 }, (_, i) => mkHist(i)),
        }),
      (err) => err.statusCode === 400 && err.code === 'INVALID_HISTORY_RECORDS',
    );

    // Unexpected property inside history record rejected
    await assert.rejects(
      () =>
        client.analyzeWithAgent({
          userId: USER_A_ID,
          fileBuffer: TINY_PNG,
          filename: 'c.png',
          mimeType: 'image/png',
          historyRecords: [{ ...mkHist(1), storageKey: 'bad' }],
        }),
      (err) => err.statusCode === 400 && err.code === 'INVALID_HISTORY_RECORDS',
    );

    // History JSON just below vs above 65536 UTF-8 bytes
    const manyLong = Array.from({ length: 40 }, (_, i) => mkHist(i, 'é'.repeat(900)));
    assert.ok(Buffer.byteLength(JSON.stringify(manyLong), 'utf8') > MAX_HISTORY_JSON_BYTES);
    await assert.rejects(
      () =>
        client.analyzeWithAgent({
          userId: USER_A_ID,
          fileBuffer: TINY_PNG,
          filename: 'c.png',
          mimeType: 'image/png',
          historyRecords: manyLong,
        }),
      (err) => err.statusCode === 400 && err.code === 'INVALID_HISTORY_RECORDS',
    );

    const fitting = Array.from({ length: 10 }, (_, i) => mkHist(i, 'é'.repeat(200)));
    assert.ok(Buffer.byteLength(JSON.stringify(fitting), 'utf8') < MAX_HISTORY_JSON_BYTES);
    await client.analyzeWithAgent({
      userId: USER_A_ID,
      fileBuffer: TINY_PNG,
      filename: 'c.png',
      mimeType: 'image/png',
      historyRecords: fitting,
    });
    assert.equal(fetchCalled, true);

    // Selected records are preserved when >50 history records exist on lesion
    const { lesionId, rec1Id, rec2Id } = await seedLesionWithRecords({
      storageService,
      stores,
      userId: USER_A_ID,
      name: 'Many Records Lesion',
      timestamps: ['2025-01-01T00:00:00.000Z', '2026-06-01T00:00:00.000Z'],
    });
    const baseRec = stores.records.find((r) => r.recordId === rec1Id);
    for (let i = 0; i < 55; i++) {
      stores.records.push({
        _id: `807f1f77bcf86cd79999${String(i).padStart(4, '0')}`,
        userId: USER_A_ID,
        lesionId,
        lesionRef: baseRec.lesionRef,
        recordId: `rec_extra_${i}`,
        imageReference: baseRec.imageReference,
        uploadTimestamp: new Date(Date.UTC(2026, 0, 1 + (i % 28), 0, 0, 0)),
        notes: 'Extra history',
        isOriginal: false,
        imageValidationStatus: 'validated',
      });
    }
    analyzeCalls.length = 0;
    nextAnalyzeBehavior = (args) =>
      makeAgentAnalyzePayload({
        lesionId: args.context.lesion_id,
        previousRecordId: args.context.previous_record_id,
        currentRecordId: args.context.current_record_id,
      });
    const manyRes = await supertest(app)
      .post(`/api/lesions/${lesionId}/records/${rec2Id}/analyze`)
      .set('Cookie', auth.cookieA)
      .send({ previousRecordId: rec1Id, confirmSameLesion: true });
    assert.equal(manyRes.status, 200);
    assert.equal(analyzeCalls[0].historyRecords.length, 50);
    const ids = analyzeCalls[0].historyRecords.map((r) => r.record_id);
    assert.ok(ids.includes(rec1Id));
    assert.ok(ids.includes(rec2Id));
  });

  it('L-New-4: sanitizes remote Python 5xx error messages and never leaks paths or tokens', async () => {
    const client = createAgentClient({
      baseUrl: 'http://internal-python.invalid',
      internalServiceToken: 'super-secret-tok-xyz',
      fetchImpl: async () =>
        new Response(
          JSON.stringify({
            success: false,
            error: {
              code: 'INTERNAL_CRASH',
              message: 'Traceback at /app/secret/key.pem token=super-secret-tok-xyz db=mongodb://u:p@h',
            },
          }),
          { status: 500, headers: { 'content-type': 'application/json' } },
        ),
    });

    await assert.rejects(
      () =>
        client.analyzeWithAgent({
          userId: USER_A_ID,
          fileBuffer: TINY_PNG,
          filename: 'curr.png',
          mimeType: 'image/png',
        }),
      (err) => {
        assert.equal(err.statusCode, 500);
        assert.equal(err.code, 'AGENT_SERVICE_ERROR');
        assert.ok(!err.message.includes('/app/secret/key.pem'));
        assert.ok(!err.message.includes('super-secret-tok-xyz'));
        assert.ok(!err.message.includes('mongodb://'));
        return true;
      },
    );
  });

  it('L-New-5: enforces dedicated per-user analysis rate limit without limiting lesion reads', async () => {
    const strictLimiter = createStrictRateLimiter(env, { windowMs: 60000, max: 1 });
    const limitedApp = createApp({
      env,
      rateLimiter: (_req, _res, next) => next(),
      authDeps: auth.authDeps,
      lesionDeps: {
        lesionService: createLesionService(env, {
          ...stores,
          storageService,
          agentClient: {
            async assessUploadedImage() {
              return { imageQuality: { overall_status: 'acceptable' }, analysisResults: null, warnings: [] };
            },
            async analyzeWithAgent(args) {
              return makeAgentAnalyzePayload({
                lesionId: args.context.lesion_id,
                previousRecordId: args.context.previous_record_id,
                currentRecordId: args.context.current_record_id,
              });
            },
          },
        }),
        analysisRateLimiter: createAnalysisRateLimiter(env, { windowMs: 60000, max: 2 }),
      },
    });
    limitedApp.get('/api/_test/strict-check', strictLimiter, (_req, res) => {
      res.status(200).json({ ok: true });
    });

    const { lesionId, rec1Id, rec2Id } = await seedLesionWithRecords({
      storageService,
      stores,
      userId: USER_A_ID,
      name: 'Rate Limit Lesion',
      timestamps: ['2026-01-01T10:00:00.000Z', '2026-02-01T10:00:00.000Z'],
    });

    const r1 = await supertest(limitedApp)
      .post(`/api/lesions/${lesionId}/records/${rec2Id}/analyze`)
      .set('Cookie', auth.cookieA)
      .send({ previousRecordId: rec1Id, confirmSameLesion: true });
    const r2 = await supertest(limitedApp)
      .post(`/api/lesions/${lesionId}/records/${rec2Id}/analyze`)
      .set('Cookie', auth.cookieA)
      .send({ previousRecordId: rec1Id, confirmSameLesion: true });
    const r3 = await supertest(limitedApp)
      .post(`/api/lesions/${lesionId}/records/${rec2Id}/analyze`)
      .set('Cookie', auth.cookieA)
      .send({ previousRecordId: rec1Id, confirmSameLesion: true });

    assert.equal(r1.status, 200);
    assert.equal(r2.status, 200);
    assert.equal(r3.status, 429);
    assert.equal(r3.body.error.code, 'RATE_LIMIT_EXCEEDED');

    // Unrelated lesion history read MUST remain accessible
    const listRes = await supertest(limitedApp)
      .get('/api/lesions')
      .set('Cookie', auth.cookieA);
    assert.equal(listRes.status, 200);

    // Exhausting analysisRateLimiter must not share counters with strictLimiter
    let strictPass = false;
    const reqMock = { user: { id: USER_A_ID }, ip: '127.0.0.1', headers: {}, app: { get: () => false } };
    const resMock = {
      setHeader() {},
      status() { return this; },
      json() { return this; },
    };
    await new Promise((resolve) => {
      strictLimiter(reqMock, resMock, () => {
        strictPass = true;
        resolve();
      });
    });
    assert.equal(strictPass, true);
  });

  it('L-New-6: rejects tampered stored images on GET /api/lesions/:lesionId/records/:recordId/image with 422', async () => {
    const { lesionId, rec1Id } = await seedLesionWithRecords({
      storageService,
      stores,
      userId: USER_A_ID,
      name: 'Integrity Read Lesion',
      timestamps: ['2026-01-01T10:00:00.000Z', '2026-02-01T10:00:00.000Z'],
    });
    const rec = stores.records.find((r) => r.recordId === rec1Id);
    const fullPath = path.join(storageService.baseDir, ...rec.imageReference.storageKey.split('/'));
    await fs.writeFile(fullPath, Buffer.from('corrupted-tampered-bytes'));

    const res = await supertest(app)
      .get(`/api/lesions/${lesionId}/records/${rec1Id}/image`)
      .set('Cookie', auth.cookieA);
    assert.equal(res.status, 422);
    assert.equal(res.body.error.code, 'IMAGE_INTEGRITY_FAILED');
    assert.ok(!JSON.stringify(res.body).includes('originals/'));
  });

  it('M2: accepts safe degraded comparison-tool error payload carrying validated longitudinal IDs', async () => {
    const { lesionId, rec1Id, rec2Id } = await seedLesionWithRecords({
      storageService,
      stores,
      userId: USER_A_ID,
      name: 'Degraded Error Lesion',
      timestamps: ['2026-01-01T10:00:00.000Z', '2026-02-01T10:00:00.000Z'],
    });

    nextAnalyzeBehavior = (args) => {
      const p = makeAgentAnalyzePayload({
        lesionId: args.context.lesion_id,
        previousRecordId: args.context.previous_record_id,
        currentRecordId: args.context.current_record_id,
      });
      p.completion_status = 'completed_with_warnings';
      p.lesion_comparison = {
        status: 'error',
        method: 'orb_ransac_homography_v1',
        reference_source: 'longitudinal_same_lesion',
        matches: [],
        limitations: ['Comparison failed safely without fabricating matches.'],
        message: 'Lesion image comparison encountered an unexpected error.',
        reliability: null,
        comparison_id: null,
        lesion_id: args.context.lesion_id,
        previous_record_id: args.context.previous_record_id,
        current_record_id: args.context.current_record_id,
        longitudinal_details: null,
      };
      return p;
    };

    const res = await supertest(app)
      .post(`/api/lesions/${lesionId}/records/${rec2Id}/analyze`)
      .set('Cookie', auth.cookieA)
      .send({ previousRecordId: rec1Id, confirmSameLesion: true });

    assert.equal(res.status, 200);
    assert.equal(res.body.data.analysis.lesionComparison.status, 'error');
    assert.equal(res.body.data.analysis.lesionComparison.lesion_id, lesionId);
    assert.equal(res.body.data.analysis.lesionComparison.previous_record_id, rec1Id);
    assert.equal(res.body.data.analysis.lesionComparison.current_record_id, rec2Id);
  });

  it('L1: rejects malformed optional history fields, boolean/detail types, completed nulls, and strips sensitive key variants', async () => {
    const client = createAgentClient({
      baseUrl: 'http://internal-python.invalid',
      internalServiceToken: 'tok',
      fetchImpl: async () => new Response(JSON.stringify({ success: true, data: {} }), { status: 200, headers: { 'content-type': 'application/json' } }),
    });
    const baseRec = {
      user_id: USER_A_ID,
      lesion_id: 'les_1',
      record_id: 'rec_1',
      recorded_at: '2026-01-01T00:00:00.000Z',
    };
    const badHistItems = [
      { ...baseRec, summary: 'x'.repeat(501) },
      { ...baseRec, image_sha256: 'not-a-sha256' },
      { ...baseRec, quality_status: 'q'.repeat(33) },
      { ...baseRec, image_available: 'true' },
    ];
    for (const item of badHistItems) {
      await assert.rejects(
        () =>
          client.analyzeWithAgent({
            userId: USER_A_ID,
            fileBuffer: TINY_PNG,
            filename: 'c.png',
            mimeType: 'image/png',
            historyRecords: [item],
          }),
        (err) => err.statusCode === 400 && err.code === 'INVALID_HISTORY_RECORDS',
      );
    }

    const { lesionId, rec1Id, rec2Id } = await seedLesionWithRecords({
      storageService,
      stores,
      userId: USER_A_ID,
      name: 'L1 Strict Schema Lesion',
      timestamps: ['2026-01-01T10:00:00.000Z', '2026-02-01T10:00:00.000Z'],
    });
    const base = (args) =>
      makeAgentAnalyzePayload({
        lesionId: args.context.lesion_id,
        previousRecordId: args.context.previous_record_id,
        currentRecordId: args.context.current_record_id,
      });

    const badPayloads = [
      (args) => ({ ...base(args), final_report: { ...base(args).final_report, generated_deterministically: 'yes' } }),
      (args) => ({ ...base(args), final_report: { ...base(args).final_report, preprocessing_performed: 1 } }),
      (args) => ({ ...base(args), safety_validation: { ...base(args).safety_validation, validation_details: { image_quality_performed: 'yes' } } }),
      (args) => ({ ...base(args), safety_validation: { ...base(args).safety_validation, validation_details: { prohibited_claims_detected: -1 } } }),
      (args) => ({ ...base(args), completion_status: 'completed', historical_records: null }),
      (args) => ({ ...base(args), completion_status: 'completed', lesion_comparison: null }),
    ];
    for (const mutate of badPayloads) {
      nextAnalyzeBehavior = mutate;
      const res = await supertest(app)
        .post(`/api/lesions/${lesionId}/records/${rec2Id}/analyze`)
        .set('Cookie', auth.cookieA)
        .send({ previousRecordId: rec1Id, confirmSameLesion: true });
      assert.equal(res.status, 503);
      assert.equal(res.body.error.code, 'INVALID_AGENT_RESPONSE');
    }

    nextAnalyzeBehavior = (args) => {
      const p = base(args);
      p.image_quality = {
        overall_status: 'acceptable',
        api_key: 'sk-secret',
        authorization: 'Bearer xyz',
        cookie: 'auth_token=abc',
        email: 'user@example.com',
        file_path: '/var/data/a.png',
        absolute_path: 'C:\\secret\\a.png',
      };
      return p;
    };
    const cleanRes = await supertest(app)
      .post(`/api/lesions/${lesionId}/records/${rec2Id}/analyze`)
      .set('Cookie', auth.cookieA)
      .send({ previousRecordId: rec1Id, confirmSameLesion: true });
    assert.equal(cleanRes.status, 200);
    const bodyText = JSON.stringify(cleanRes.body);
    for (const secret of ['sk-secret', 'Bearer xyz', 'auth_token=abc', 'user@example.com', '/var/data/a.png', 'C:\\\\secret\\\\a.png']) {
      assert.ok(!bodyText.includes(secret), `Unexpected sensitive value leaked: ${secret}`);
    }
  });

  it('L4: classifies malformed JSON, truncated JSON, empty body, and network failures deterministically', async () => {
    const cases = [
      {
        name: 'malformed JSON 200',
        fetchImpl: async () => new Response('{not-json-secret-body', { status: 200, headers: { 'content-type': 'application/json' } }),
        expectedCode: 'INVALID_AGENT_RESPONSE',
      },
      {
        name: 'truncated JSON 200',
        fetchImpl: async () => new Response('{"success":true,"data":{"a":', { status: 200, headers: { 'content-type': 'application/json' } }),
        expectedCode: 'INVALID_AGENT_RESPONSE',
      },
      {
        name: 'empty body 200',
        fetchImpl: async () => new Response('', { status: 200, headers: { 'content-type': 'application/json' } }),
        expectedCode: 'INVALID_AGENT_RESPONSE',
      },
      {
        name: 'malformed JSON 500',
        fetchImpl: async () => new Response('{broken-500-secret', { status: 500, headers: { 'content-type': 'application/json' } }),
        expectedCode: 'AGENT_SERVICE_ERROR',
      },
      {
        name: 'genuine network error',
        fetchImpl: async () => {
          throw new TypeError('fetch failed');
        },
        expectedCode: 'AGENT_SERVICE_UNAVAILABLE',
      },
    ];

    for (const c of cases) {
      const client = createAgentClient({
        baseUrl: 'http://internal-python.invalid',
        internalServiceToken: 'tok',
        fetchImpl: c.fetchImpl,
      });
      await assert.rejects(
        () =>
          client.analyzeWithAgent({
            userId: USER_A_ID,
            fileBuffer: TINY_PNG,
            filename: 'c.png',
            mimeType: 'image/png',
          }),
        (err) => {
          assert.equal(err.code, c.expectedCode, `${c.name}: expected ${c.expectedCode}, got ${err.code}`);
          assert.ok(!err.message.includes('secret'));
          assert.ok(!err.message.includes('SyntaxError'));
          return true;
        },
      );
    }
  });

  it('Task 1: recursively strips non-underscored, mixed-case, and nested sensitive keys without dropping report fields', async () => {
    const { lesionId, rec1Id, rec2Id } = await seedLesionWithRecords({
      storageService,
      stores,
      userId: USER_A_ID,
      name: 'Sensitive Key Filtering Lesion',
      timestamps: ['2026-01-01T10:00:00.000Z', '2026-02-01T10:00:00.000Z'],
    });

    nextAnalyzeBehavior = (args) => {
      const p = makeAgentAnalyzePayload({
        lesionId: args.context.lesion_id,
        previousRecordId: args.context.previous_record_id,
        currentRecordId: args.context.current_record_id,
      });
      p.image_quality = {
        overall_status: 'acceptable',
        absolutepath: 'C:\\secret\\abs.png',
        AbsolutePath: 'C:\\secret\\abs2.png',
        localpath: '/var/local/img.png',
        'Local-Path': '/var/local/img2.png',
        mongodburi: 'mongodb://u:p@host/db',
        MongoDb_URI: 'mongodb+srv://u2:p2@cluster/db',
        setcookie: 'auth=cookie1',
        'Set-Cookie': 'auth=cookie2',
        xapikey: 'k-plain',
        'X-API-Key': 'k-hyphen',
        nested_meta: {
          AccessToken: 'tok-access',
          Client_Secret: 'sec-client',
          'Proxy-Authorization': 'Basic abc',
          RedisUrl: 'redis://secret@redis:6379',
          Private_Key: '-----BEGIN KEY-----',
          DiskPath: '/mnt/disk/a.png',
          UserEmail: 'priv@example.com',
          PasswordHash: '$2a$10$hash',
          'Session-Id': 'sess-999',
          Internal_Service_Token: 'ist-999',
          kept_note: 'safe educational context',
        },
      };
      p.visual_features = {
        overall_reliability: 'experimental_computed',
        disclaimer: 'Experimental visual observations only.',
        artifacts: { previous_png_b64: 'iVBORw0KGgo=' },
      };
      p.lesion_comparison.longitudinal_details = {
        alignment: { status: 'succeeded', is_reliable: true, inlier_matches: 18 },
        'x-internal-service-token': 'internal-leak',
      };
      return p;
    };

    const res = await supertest(app)
      .post(`/api/lesions/${lesionId}/records/${rec2Id}/analyze`)
      .set('Cookie', auth.cookieA)
      .send({ previousRecordId: rec1Id, confirmSameLesion: true });

    assert.equal(res.status, 200);
    const analysis = res.body.data.analysis;
    const raw = JSON.stringify(res.body);
    for (const secret of [
      'C:\\\\secret\\\\abs.png',
      'C:\\\\secret\\\\abs2.png',
      '/var/local/img.png',
      '/var/local/img2.png',
      'mongodb://u:p@host/db',
      'mongodb+srv://u2:p2@cluster/db',
      'auth=cookie1',
      'auth=cookie2',
      'k-plain',
      'k-hyphen',
      'tok-access',
      'sec-client',
      'Basic abc',
      'redis://secret@redis:6379',
      'BEGIN KEY',
      '/mnt/disk/a.png',
      'priv@example.com',
      '$2a$10$hash',
      'sess-999',
      'ist-999',
      'iVBORw0KGgo=',
      'internal-leak',
    ]) {
      assert.ok(!raw.includes(secret), `Sensitive value leaked: ${secret}`);
    }
    // Legitimate fields remain preserved
    assert.equal(analysis.imageQuality.overall_status, 'acceptable');
    assert.equal(analysis.imageQuality.nested_meta.kept_note, 'safe educational context');
    assert.equal(analysis.visualFeatures.overall_reliability, 'experimental_computed');
    assert.equal(analysis.visualFeatures.disclaimer, 'Experimental visual observations only.');
    assert.equal(analysis.lesionComparison.longitudinal_details.alignment.inlier_matches, 18);
  });

  it('Task 5: strictly validates nested image_quality, image_preprocessing, visual_features, and longitudinal_details schemas', async () => {
    const { lesionId, rec1Id, rec2Id } = await seedLesionWithRecords({
      storageService,
      stores,
      userId: USER_A_ID,
      name: 'Nested Schema Lesion',
      timestamps: ['2026-01-01T10:00:00.000Z', '2026-02-01T10:00:00.000Z'],
    });
    const shaA = 'a'.repeat(64);
    const shaB = 'b'.repeat(64);

    const makeFullValid = (args) => {
      const p = makeAgentAnalyzePayload({
        lesionId: args.context.lesion_id,
        previousRecordId: args.context.previous_record_id,
        currentRecordId: args.context.current_record_id,
      });
      p.image_quality = {
        overall_status: 'acceptable',
        blur: { status: 'good', laplacian_variance: 245.5, finding: 'sharp' },
        brightness: {
          status: 'good',
          mean: 140.2,
          median: 142.0,
          std: 22.1,
          min_value: 20,
          max_value: 230,
          underexposed_ratio: 0.01,
          overexposed_ratio: 0.02,
          finding: 'balanced',
        },
        illumination: {
          status: 'good',
          grid_rows: 3,
          grid_cols: 3,
          regional_means: [138, 140, 141, 139, 142, 140, 138, 141, 142],
          regional_mean_std: 1.5,
          regional_mean_range: 4.0,
          coefficient_of_variation: 0.01,
          finding: 'even',
        },
        warnings: [],
        analyzed_width: 240,
        analyzed_height: 240,
        downscaled_for_analysis: false,
        thresholds_used: { blur_poor_threshold: 100.0 },
        processing_time_ms: 8.2,
        disclaimer: 'Computational heuristics only.',
      };
      p.image_preprocessing = {
        original_width: 240,
        original_height: 240,
        original_channels: 3,
        output_width: 240,
        output_height: 240,
        output_channels: 3,
        original_aspect_ratio: 1.0,
        output_aspect_ratio: 1.0,
        aspect_ratio_delta: 0.0,
        original_color_space: 'BGR',
        output_color_space: 'RGB',
        was_resized: false,
        scale_factor: 1.0,
        resize_strategy: 'no_upscale',
        interpolation: 'none',
        channel_order_converted: true,
        original_preserved: true,
        output_dtype: 'uint8',
        normalization_range: [0.0, 1.0],
        rgb_channel_means_normalized: [0.5, 0.52, 0.48],
        rgb_channel_stds_normalized: [0.1, 0.11, 0.09],
        processing_time_ms: 2.5,
        validation: {
          detected_format: 'png',
          width: 240,
          height: 240,
          file_size_bytes: 12345,
          sha256: shaA,
        },
      };
      p.visual_features = {
        overall_reliability: 'experimental_computed',
        segmentation: {
          status: 'succeeded',
          method: 'lab_otsu',
          is_reliable: true,
          mask_pixel_count: 500,
          image_area_fraction: 0.08,
          border_touch_fraction: 0.0,
          foreground_background_delta_e: 18.4,
          competing_regions_detected: 0,
          failure_reason: null,
        },
        asymmetry: {
          status: 'unavailable',
          method: null,
          horizontal_flip_asymmetry: null,
          vertical_flip_asymmetry: null,
          combined_asymmetry_index: null,
          principal_axis_angle_deg: null,
          reason: 'Isotropic region.',
        },
        border: {
          status: 'computed',
          contour_area_px2: 498.5,
          perimeter_px: 88.2,
          convex_hull_area_px2: 505.0,
          convex_hull_perimeter_px: 86.0,
          circularity: 0.81,
          solidity: 0.98,
          convexity: 0.97,
          reason: null,
        },
        color_variation: {
          status: 'computed',
          lab_l: { mean: 45.0, std: 5.0, min_value: 30.0, max_value: 60.0 },
          lab_a: { mean: 12.0, std: 2.0, min_value: 8.0, max_value: 16.0 },
          lab_b: { mean: 10.0, std: 2.5, min_value: 6.0, max_value: 15.0 },
          hsv_hue_circular_mean_deg: null,
          hsv_hue_circular_variance: null,
          hsv_saturation: { mean: 80.0, std: 10.0, min_value: 50.0, max_value: 120.0 },
          hsv_value: { mean: 110.0, std: 12.0, min_value: 80.0, max_value: 140.0 },
          lab_color_spread_std: 6.1,
          distinct_quantized_color_bins: 4,
          reason: null,
        },
        shape: {
          status: 'computed',
          bbox_x_px: 90,
          bbox_y_px: 90,
          bbox_width_px: 40,
          bbox_height_px: 42,
          bbox_aspect_ratio: 0.95,
          extent: 0.72,
          equivalent_diameter_px: 25.2,
          major_axis_px: 41.0,
          minor_axis_px: 39.0,
          elongation_ratio: 1.05,
          unit: 'px',
          reason: null,
        },
        area: {
          status: 'computed',
          pixel_area: 500,
          contour_area_px2: 498.5,
          image_total_pixels: 57600,
          image_area_fraction: 0.0087,
          area_unit: 'px^2',
          physical_scale_calibrated: false,
          physical_area_mm2: null,
          physical_diameter_mm: null,
          calibration_note: 'No validated scale reference.',
          reason: null,
        },
        warnings: [],
        analyzed_width: 240,
        analyzed_height: 240,
        was_downscaled_for_analysis: false,
        processing_time_ms: 14.1,
        disclaimer: 'Experimental only.',
      };
      p.lesion_comparison.longitudinal_details = {
        comparison_id: 'cmp_agent_1',
        lesion_id: args.context.lesion_id,
        previous_record_id: args.context.previous_record_id,
        current_record_id: args.context.current_record_id,
        comparison_timestamp: '2026-02-01T10:00:00.000Z',
        user_confirmed_same_lesion: true,
        reliability: 'limited',
        reliability_reasons: ['Minor illumination variation.'],
        previous_image_quality: {
          record_id: args.context.previous_record_id,
          overall_status: 'acceptable',
          blur_status: 'good',
          blur_variance: 220.0,
          brightness_status: 'good',
          brightness_mean: 135.0,
          illumination_status: 'good',
          width: 240,
          height: 240,
          detected_format: 'png',
          sha256: shaA,
          warnings: [],
        },
        current_image_quality: {
          record_id: args.context.current_record_id,
          overall_status: 'fair',
          blur_status: 'warning',
          blur_variance: 150.0,
          brightness_status: 'good',
          brightness_mean: 140.0,
          illumination_status: 'warning',
          width: 240,
          height: 240,
          detected_format: 'png',
          sha256: shaB,
          warnings: ['Soft focus.'],
        },
        alignment: {
          status: 'succeeded',
          method: 'orb_ransac_homography_v1',
          is_reliable: true,
          keypoints_previous: 120,
          keypoints_current: 115,
          good_matches: 40,
          inlier_matches: 22,
          inlier_ratio: 0.55,
          estimated_scale_ratio: 1.01,
          estimated_rotation_deg: 2.5,
          estimated_translation_px: [3.2, -1.5],
          aspect_ratio_distortion: 1.02,
          corner_area_ratio: 0.99,
          reason: null,
          warnings: [],
          note: 'Geometric alignment only.',
        },
        detected_differences: {
          scale_difference_detected: false,
          resolution_difference_detected: false,
          lighting_difference_detected: true,
          color_difference: {
            status: 'not_assessable',
            global_luminance_delta_l: 2.1,
            global_color_shift_delta_e: null,
            region_mean_delta_l: null,
            region_mean_delta_a: null,
            region_mean_delta_b: null,
            region_mean_delta_e: null,
            normalized_difference_mean_delta_e: null,
            normalized_difference_p95_delta_e: null,
            high_difference_pixel_fraction: null,
            lighting_compensation_applied: false,
            background_reference_used: false,
            reason: 'Not assessable.',
            note: 'Not medically equivalent.',
          },
          shape_boundary_difference: {
            status: 'unavailable',
            previous_segmentation_status: 'succeeded',
            current_segmentation_status: 'unreliable',
            previous_area_px2: 500.0,
            current_area_px2: null,
            aligned_area_ratio: null,
            previous_circularity: 0.81,
            current_circularity: null,
            circularity_delta: null,
            previous_solidity: 0.98,
            current_solidity: null,
            solidity_delta: null,
            previous_aspect_ratio: 0.95,
            current_aspect_ratio: null,
            aspect_ratio_delta: null,
            mask_iou_after_alignment: null,
            mask_clipped_after_alignment: false,
            previous_preprocess_scale: 1.0,
            current_preprocess_scale: 1.0,
            unit: 'processed_image_space_pixels_uncalibrated',
            reason: 'Current segmentation unreliable.',
            note: 'Uncalibrated pixel comparisons.',
          },
          summary_observations: [],
        },
        unavailable_measurements: ['region_mean_delta_e'],
        warnings: [],
        limitations: ['Experimental photographic comparison only.'],
        disclaimer: 'Educational only.',
      };
      p.final_report.computational_findings = {
        image_quality: { overall_status: 'acceptable' },
        image_preprocessing: p.image_preprocessing,
        visual_features: p.visual_features,
      };
      return p;
    };

    // Positive: full contract accepted, null/not_assessable values preserved as null (never 0)
    nextAnalyzeBehavior = makeFullValid;
    const okRes = await supertest(app)
      .post(`/api/lesions/${lesionId}/records/${rec2Id}/analyze`)
      .set('Cookie', auth.cookieA)
      .send({ previousRecordId: rec1Id, confirmSameLesion: true });
    assert.equal(okRes.status, 200, JSON.stringify(okRes.body));
    const okA = okRes.body.data.analysis;
    assert.equal(okA.visualFeatures.asymmetry.combined_asymmetry_index, null);
    assert.equal(okA.visualFeatures.area.physical_area_mm2, null);
    assert.equal(okA.lesionComparison.longitudinal_details.detected_differences.color_difference.normalized_difference_mean_delta_e, null);
    assert.equal(okA.lesionComparison.longitudinal_details.detected_differences.shape_boundary_difference.mask_iou_after_alignment, null);

    // Negative cases across all 4 nested sections
    const invalidCases = [
      ['image_quality bad status', (a) => ({ ...makeFullValid(a), image_quality: { overall_status: 'diagnosed' } })],
      ['image_quality negative blur', (a) => ({ ...makeFullValid(a), image_quality: { overall_status: 'acceptable', blur: { status: 'good', laplacian_variance: -1 } } })],
      ['image_quality brightness > 255', (a) => ({ ...makeFullValid(a), image_quality: { overall_status: 'acceptable', brightness: { status: 'good', mean: 300 } } })],
      ['image_quality ratio > 1', (a) => ({ ...makeFullValid(a), image_quality: { overall_status: 'acceptable', brightness: { status: 'good', overexposed_ratio: 1.5 } } })],
      ['image_quality oversized array', (a) => ({ ...makeFullValid(a), image_quality: { overall_status: 'acceptable', illumination: { regional_means: Array(51).fill(100) } } })],
      ['image_quality excessive nesting', (a) => ({ ...makeFullValid(a), image_quality: { overall_status: 'acceptable', a: { b: { c: { d: { e: 1 } } } } } })],
      ['image_preprocessing missing dims', (a) => ({ ...makeFullValid(a), image_preprocessing: { was_resized: false, original_preserved: true } })],
      ['image_preprocessing bad was_resized', (a) => { const p = makeFullValid(a); p.image_preprocessing.was_resized = 'no'; return p; }],
      ['image_preprocessing bad tuple len', (a) => { const p = makeFullValid(a); p.image_preprocessing.rgb_channel_means_normalized = [0.1, 0.2]; return p; }],
      ['image_preprocessing bad sha256', (a) => { const p = makeFullValid(a); p.image_preprocessing.validation.sha256 = 'bad'; return p; }],
      ['visual_features bad reliability', (a) => ({ ...makeFullValid(a), visual_features: { overall_reliability: 'malignant' } })],
      ['visual_features fabricated mm without calibration', (a) => { const p = makeFullValid(a); p.visual_features.area.physical_area_mm2 = 12.5; return p; }],
      ['visual_features negative channel std', (a) => { const p = makeFullValid(a); p.visual_features.color_variation.lab_l.std = -0.5; return p; }],
      ['visual_features bad segmentation status', (a) => { const p = makeFullValid(a); p.visual_features.segmentation.status = 'unknown'; return p; }],
      ['longitudinal_details wrong lesion_id', (a) => { const p = makeFullValid(a); p.lesion_comparison.longitudinal_details.lesion_id = 'les_wrong'; return p; }],
      ['longitudinal_details unconfirmed', (a) => { const p = makeFullValid(a); p.lesion_comparison.longitudinal_details.user_confirmed_same_lesion = false; return p; }],
      ['longitudinal_details bad alignment status', (a) => { const p = makeFullValid(a); p.lesion_comparison.longitudinal_details.alignment.status = 'maybe'; return p; }],
      ['longitudinal_details inlier_ratio > 1', (a) => { const p = makeFullValid(a); p.lesion_comparison.longitudinal_details.alignment.inlier_ratio = 1.2; return p; }],
      ['longitudinal_details bad translation tuple', (a) => { const p = makeFullValid(a); p.lesion_comparison.longitudinal_details.alignment.estimated_translation_px = [1]; return p; }],
      ['longitudinal_details bad color status', (a) => { const p = makeFullValid(a); p.lesion_comparison.longitudinal_details.detected_differences.color_difference.status = 'changed'; return p; }],
      ['longitudinal_details mask IoU > 1', (a) => { const p = makeFullValid(a); p.lesion_comparison.longitudinal_details.detected_differences.shape_boundary_difference.mask_iou_after_alignment = 1.5; return p; }],
      ['longitudinal_details oversized string', (a) => { const p = makeFullValid(a); p.lesion_comparison.longitudinal_details.alignment.reason = 'x'.repeat(1600); return p; }],
      ['computational_findings bad nested quality', (a) => { const p = makeFullValid(a); p.final_report.computational_findings.image_quality = { overall_status: 'bad' }; return p; }],
    ];

    for (const [label, mutate] of invalidCases) {
      nextAnalyzeBehavior = mutate;
      const res = await supertest(app)
        .post(`/api/lesions/${lesionId}/records/${rec2Id}/analyze`)
        .set('Cookie', auth.cookieA)
        .send({ previousRecordId: rec1Id, confirmSameLesion: true });
      assert.equal(res.status, 503, `${label}: expected 503, got ${res.status}`);
      assert.equal(res.body.error.code, 'INVALID_AGENT_RESPONSE', `${label}: wrong error code`);
    }

    // Non-finite numeric value inside nested object rejected by unit check via Infinity
    nextAnalyzeBehavior = (a) => {
      const p = makeFullValid(a);
      p.image_quality.blur.laplacian_variance = Number.POSITIVE_INFINITY;
      return p;
    };
    const infRes = await supertest(app)
      .post(`/api/lesions/${lesionId}/records/${rec2Id}/analyze`)
      .set('Cookie', auth.cookieA)
      .send({ previousRecordId: rec1Id, confirmSameLesion: true });
    assert.equal(infRes.status, 503);
    assert.equal(infRes.body.error.code, 'INVALID_AGENT_RESPONSE');
  });

  it('uses analysisTimeoutMs strictly for /agent/analyze while keeping timeoutMs for other endpoints', async () => {
    const client = createAgentClient({
      baseUrl: 'http://fake-agent',
      internalServiceToken: 'tok-test',
      timeoutMs: 40,
      analysisTimeoutMs: 250,
      fetchImpl: async (url, init) => {
        const delayMs = url.endsWith('/agent/analyze') ? 100 : 100;
        await new Promise((resolve, reject) => {
          const t = setTimeout(resolve, delayMs);
          init.signal.addEventListener('abort', () => {
            clearTimeout(t);
            const err = new Error('aborted');
            err.name = 'AbortError';
            reject(err);
          });
        });
        if (url.endsWith('/agent/analyze')) {
          return new Response(JSON.stringify({ success: true, data: { request_id: 'r1' } }), {
            status: 200,
            headers: { 'content-type': 'application/json' },
          });
        }
        return new Response(JSON.stringify({ success: true, data: {} }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        });
      },
    });

    // Ordinary image quality endpoint aborts at timeoutMs (40ms < 100ms) and degrades cleanly
    const qualityRes = await client.assessUploadedImage({
      buffer: TINY_PNG,
      filename: 'a.png',
      mimeType: 'image/png',
    });
    assert.equal(qualityRes.imageValidationStatus, 'unvalidated_service_unavailable');
    assert.ok(qualityRes.warnings.some((w) => w.includes('AGENT_SERVICE_TIMEOUT')));

    // /agent/analyze succeeds within analysisTimeoutMs (250ms > 100ms)
    const analyzeRes = await client.analyzeWithAgent({
      userId: USER_A_ID,
      fileBuffer: TINY_PNG,
      filename: 'curr.png',
      mimeType: 'image/png',
      analysisRequest: 'Check image.',
    });
    assert.equal(analyzeRes.request_id, 'r1');
  });
});
