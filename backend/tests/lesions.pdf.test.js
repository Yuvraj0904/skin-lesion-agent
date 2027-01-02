import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { describe, it } from 'node:test';
import mongoose from 'mongoose';
import request from 'supertest';
import { createApp } from '../src/app.js';
import { loadEnv } from '../src/config/env.js';
import { AUTH_COOKIE_NAME } from '../src/constants/security.js';
import { createAgentClient } from '../src/services/agentClient.service.js';
import { signAuthToken } from '../src/utils/jwt.js';

const BASE_ENV = {
  NODE_ENV: 'test',
  PORT: '5000',
  MONGODB_URI: 'mongodb://localhost:27017/dermaguard_test',
  JWT_SECRET: 'test-jwt-secret-key-at-least-32-characters-long',
  FRONTEND_URL: 'http://localhost:5173',
  AGENT_SERVICE_URL: 'http://agent-service:8000',
  INTERNAL_SERVICE_TOKEN: 'internal-secret-token-phase6-xyz',
  COOKIE_SECURE: 'false',
};

function makeFakeModel(rows) {
  return {
    findOne(query) {
      const match = rows.find((row) =>
        Object.entries(query).every(([k, v]) => String(row[k]) === String(v)),
      );
      const chain = {
        sort() {
          return chain;
        },
        select() {
          return chain;
        },
        lean: async () => (match ? { ...match } : null),
      };
      return chain;
    },
  };
}

describe('Phase 6 — POST /api/lesions/:lesionId/records/:currentRecordId/report/pdf', () => {
  const env = loadEnv(BASE_ENV);
  const userAId = new mongoose.Types.ObjectId();
  const userBId = new mongoose.Types.ObjectId();
  const tokenA = signAuthToken({
    subject: String(userAId),
    jwtSecret: env.jwtSecret,
    expiresInMs: 60000,
  });
  const tokenB = signAuthToken({
    subject: String(userBId),
    jwtSecret: env.jwtSecret,
    expiresInMs: 60000,
  });

  const users = [
    { _id: userAId, name: 'User A', email: 'a@example.test', createdAt: new Date(), updatedAt: new Date() },
    { _id: userBId, name: 'User B', email: 'b@example.test', createdAt: new Date(), updatedAt: new Date() },
  ];
  const lesions = [
    { userId: userAId, lesionId: 'les_owner_a', name: 'Synthetic A', description: 'QA' },
  ];
  const photo = Buffer.from('a synthetic photograph');
  const photoDigest = createHash('sha256').update(photo).digest('hex');
  const records = [
    {
      userId: userAId,
      lesionId: 'les_owner_a',
      recordId: 'rec_a_1',
      uploadTimestamp: new Date('2026-12-20T10:00:00Z'),
      notes: 'Taken in daylight.',
      imageReference: { storageKey: 'owner-a/photo.png', sha256: photoDigest, mimeType: 'image/png', originalFilename: 'a.png' },
      imageQuality: { overall_status: 'fair' },
      analysisResults: { overall_reliability: 'experimental_computed' },
    },
  ];
  const comparisons = [];

  function buildApp(fetchImpl) {
    const UserModel = {
      findById(id) {
        const u = users.find((x) => String(x._id) === String(id)) ?? null;
        return {
          select() {
            return { lean: async () => (u ? { ...u } : null) };
          },
        };
      },
    };
    const agentClient = createAgentClient({
      baseUrl: env.agentServiceUrl,
      internalServiceToken: env.internalServiceToken,
      timeoutMs: 5000,
      fetchImpl,
    });
    return createApp({
      env,
      authDeps: { UserModel },
      lesionDeps: {
        LesionModel: makeFakeModel(lesions),
        LesionRecordModel: makeFakeModel(records),
        LesionComparisonModel: makeFakeModel(comparisons),
        storageService: {
          async readImageBuffer(key) {
            assert.equal(key, 'owner-a/photo.png');
            return photo;
          },
        },
        agentClient,
      },
    });
  }

  it('streams a valid PDF with secure headers for the authenticated owner and hides internal token', async () => {
    let seenToken = null;
    let seenUserHeader = null;
    let seenBody = null;
    const fakePdf = Buffer.from('%PDF-1.4\n%fake-pdf\n%%EOF\n', 'ascii');
    const app = buildApp(async (url, opts) => {
      assert.equal(url, 'http://agent-service:8000/api/v1/reports/pdf');
      seenToken = opts.headers['X-Internal-Service-Token'];
      seenUserHeader = opts.headers['X-Authenticated-User-Id'];
      seenBody = JSON.parse(opts.body);
      return new Response(fakePdf, {
        status: 200,
        headers: { 'content-type': 'application/pdf' },
      });
    });

    const res = await request(app)
      .post('/api/lesions/les_owner_a/records/rec_a_1/report/pdf')
      .set('Cookie', `${AUTH_COOKIE_NAME}=${tokenA}`)
      .send({
        educationalExplanation: 'Educational summary based strictly on measured outputs.',
        warnings: ['Uneven lighting warning'],
      })
      .buffer(true)
      .parse((r, cb) => {
        const chunks = [];
        r.on('data', (c) => chunks.push(c));
        r.on('end', () => cb(null, Buffer.concat(chunks)));
      });

    assert.equal(res.status, 200);
    assert.match(res.headers['content-type'], /application\/pdf/);
    assert.equal(
      res.headers['content-disposition'],
      'attachment; filename="DermaGuard-Skin-Assessment.pdf"',
    );
    assert.equal(res.headers['cache-control'], 'private, no-store');
    assert.equal(res.headers['x-content-type-options'], 'nosniff');
    assert.ok(Buffer.isBuffer(res.body) && res.body.subarray(0, 5).toString('ascii') === '%PDF-');
    assert.equal(seenToken, env.internalServiceToken);
    assert.equal(seenUserHeader, String(userAId));
    assert.equal(seenBody.lesion_id, 'les_owner_a');
    assert.equal(seenBody.current_record_id, 'rec_a_1');
    assert.equal(seenBody.image_sha256, photoDigest);
    assert.equal(seenBody.photo_base64, photo.toString('base64'));
    assert.equal(seenBody.notes, 'Taken in daylight.');
    assert.equal(seenBody.patient_name, undefined);
    assert.ok(!res.body.toString('utf8').includes(env.internalServiceToken));
    assert.ok(!JSON.stringify(res.headers).includes(env.internalServiceToken));
  });

  it('rejects unauthenticated requests with 401', async () => {
    const app = buildApp(async () => {
      throw new Error('should not call agent-service');
    });
    const res = await request(app)
      .post('/api/lesions/les_owner_a/records/rec_a_1/report/pdf')
      .send({});
    assert.equal(res.status, 401);
  });

  it('rejects cross-user lesion access with 404', async () => {
    const app = buildApp(async () => {
      throw new Error('should not call agent-service');
    });
    const res = await request(app)
      .post('/api/lesions/les_owner_a/records/rec_a_1/report/pdf')
      .set('Cookie', `${AUTH_COOKIE_NAME}=${tokenB}`)
      .send({});
    assert.equal(res.status, 404);
  });

  it('rejects missing record and invalid identifiers/body fields', async () => {
    const app = buildApp(async () => {
      throw new Error('should not call agent-service');
    });
    const rBadParam = await request(app)
      .post('/api/lesions/..%2Fbad/records/rec_a_1/report/pdf')
      .set('Cookie', `${AUTH_COOKIE_NAME}=${tokenA}`)
      .send({});
    assert.equal(rBadParam.status, 400);

    const rMissingRec = await request(app)
      .post('/api/lesions/les_owner_a/records/rec_does_not_exist/report/pdf')
      .set('Cookie', `${AUTH_COOKIE_NAME}=${tokenA}`)
      .send({});
    assert.equal(rMissingRec.status, 404);

    const rExtraField = await request(app)
      .post('/api/lesions/les_owner_a/records/rec_a_1/report/pdf')
      .set('Cookie', `${AUTH_COOKIE_NAME}=${tokenA}`)
      .send({ safetyPassed: true });
    assert.equal(rExtraField.status, 400);
  });

  it('returns 503 when agent-service is unavailable and 422 on safety rejection', async () => {
    const downApp = buildApp(async () => {
      throw new TypeError('fetch failed');
    });
    const rDown = await request(downApp)
      .post('/api/lesions/les_owner_a/records/rec_a_1/report/pdf')
      .set('Cookie', `${AUTH_COOKIE_NAME}=${tokenA}`)
      .send({});
    assert.equal(rDown.status, 503);
    assert.equal(rDown.body.error.code, 'AGENT_SERVICE_UNAVAILABLE');

    const unsafeApp = buildApp(async () =>
      new Response(
        JSON.stringify({
          success: false,
          error: { code: 'REPORT_SAFETY_REJECTED', message: 'blocked' },
        }),
        { status: 422, headers: { 'content-type': 'application/json' } },
      ),
    );
    const rUnsafe = await request(unsafeApp)
      .post('/api/lesions/les_owner_a/records/rec_a_1/report/pdf')
      .set('Cookie', `${AUTH_COOKIE_NAME}=${tokenA}`)
      .send({ educationalExplanation: 'You have melanoma.' });
    assert.equal(rUnsafe.status, 422);
    assert.equal(rUnsafe.body.error.code, 'REPORT_SAFETY_REJECTED');

    const rDup = await request(unsafeApp)
      .post('/api/lesions/les_owner_a/records/rec_a_1/report/pdf')
      .set('Cookie', `${AUTH_COOKIE_NAME}=${tokenA}`)
      .send({ previousRecordId: 'rec_a_1' });
    assert.equal(rDup.status, 400);
    assert.equal(rDup.body.error.code, 'DUPLICATE_RECORD_SELECTION');

    const rBadCmp = await request(unsafeApp)
      .post('/api/lesions/les_owner_a/records/rec_a_1/report/pdf')
      .set('Cookie', `${AUTH_COOKIE_NAME}=${tokenA}`)
      .send({ comparisonId: 'cmp_wrong_pair' });
    assert.equal(rBadCmp.status, 404);
    assert.equal(rBadCmp.body.error.code, 'COMPARISON_NOT_FOUND');

    const truncatedApp = buildApp(async () =>
      new Response(Buffer.from('%PDF-1.4\ntruncated', 'ascii'), {
        status: 200,
        headers: { 'content-type': 'application/pdf' },
      }),
    );
    const rTrunc = await request(truncatedApp)
      .post('/api/lesions/les_owner_a/records/rec_a_1/report/pdf')
      .set('Cookie', `${AUTH_COOKIE_NAME}=${tokenA}`)
      .send({});
    assert.equal(rTrunc.status, 503);
    assert.equal(rTrunc.body.error.code, 'INVALID_AGENT_RESPONSE');
  });
});
