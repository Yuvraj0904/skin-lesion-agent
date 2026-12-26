import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import fs from 'node:fs/promises';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import supertest from 'supertest';
import { createApp } from '../src/app.js';
import { loadEnv } from '../src/config/env.js';
import { AUTH_COOKIE_NAME } from '../src/constants/security.js';
import { createAgentClient } from '../src/services/agentClient.service.js';
import { createImageStorageService } from '../src/services/imageStorage.service.js';
import { createLesionService } from '../src/services/lesion.service.js';
import { signAuthToken } from '../src/utils/jwt.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '../..');
const AGENT_SERVICE_DIR = path.join(REPO_ROOT, 'agent-service');
const PYTHON_BIN =
  process.platform === 'win32'
    ? path.join(AGENT_SERVICE_DIR, '.venv', 'Scripts', 'python.exe')
    : path.join(AGENT_SERVICE_DIR, '.venv', 'bin', 'python');

const INTERNAL_TOKEN = 'h3-real-http-integration-token-987654';
const USER_A_ID = '507f1f77bcf86cd799439011';
const USER_B_ID = '507f1f77bcf86cd799439022';

function getFreePort() {
  return new Promise((resolve, reject) => {
    const server = net.createServer();
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      server.close((err) => (err ? reject(err) : resolve(addr.port)));
    });
    server.on('error', reject);
  });
}

async function waitForHealth(baseUrl, timeoutMs = 15000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(`${baseUrl}/health`);
      if (res.ok) return;
    } catch {
      // Wait for uvicorn startup
    }
    await new Promise((r) => setTimeout(r, 200));
  }
  throw new Error(`Python test server did not become ready at ${baseUrl}`);
}

function generateTestImages(pythonBin, outDir) {
  return new Promise((resolve, reject) => {
    const script = [
      'import cv2, numpy as np, pathlib, sys',
      'out = pathlib.Path(sys.argv[1])',
      'rng = np.random.default_rng(42)',
      'img = np.full((240, 240, 3), (185, 195, 210), dtype=np.uint8)',
      'noise = rng.integers(-18, 19, size=img.shape, dtype=np.int16)',
      'img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)',
      'cv2.circle(img, (120, 120), 48, (75, 95, 130), -1)',
      'cv2.circle(img, (105, 110), 12, (60, 72, 105), -1)',
      'cv2.imwrite(str(out / "prev.png"), img)',
      'M = cv2.getRotationMatrix2D((120, 120), 3.0, 1.0)',
      'curr = cv2.warpAffine(img, M, (240, 240), borderMode=cv2.BORDER_REFLECT)',
      'cv2.imwrite(str(out / "curr.png"), curr)',
      'poor = np.full((240, 240, 3), (30, 30, 30), dtype=np.uint8)',
      'cv2.imwrite(str(out / "poor.png"), poor)',
      'sharp_a = np.full((240, 240, 3), (185, 195, 205), dtype=np.uint8)',
      'cv2.rectangle(sharp_a, (20, 20), (80, 80), (40, 40, 40), -1)',
      'cv2.imwrite(str(out / "sharp_a.png"), sharp_a)',
      'sharp_b = np.full((240, 240, 3), (190, 180, 175), dtype=np.uint8)',
      'cv2.circle(sharp_b, (180, 180), 35, (20, 50, 90), -1)',
      'cv2.line(sharp_b, (10, 220), (220, 10), (30, 30, 30), 3)',
      'cv2.imwrite(str(out / "sharp_b.png"), sharp_b)',
    ].join('; ');

    const proc = spawn(pythonBin, ['-c', script, outDir], { stdio: 'pipe' });
    let stderr = '';
    proc.stderr.on('data', (chunk) => {
      stderr += chunk.toString();
    });
    proc.on('close', (code) => {
      if (code === 0) resolve();
      else reject(new Error(`Failed to generate test images (code ${code}): ${stderr}`));
    });
  });
}

function startPythonTestServer({ port, storageDir, token }) {
  // Launches the real FastAPI app with a deterministic scripted LangGraph model (no live Gemini key).
  const bootstrapCode = `
import os, sys
from langchain_core.messages import AIMessage
import uvicorn
from app.config.settings import load_settings
from app.factory import create_app
from app.workflows.lesion_analysis_graph import build_lesion_analysis_graph

class ScriptedBound:
    async def ainvoke(self, messages, config=None):
        idx = sum(1 for m in messages if isinstance(m, AIMessage))
        # Ensure raw PNG bytes never enter Gemini messages
        serialized = "\\n".join(str(getattr(m, "content", "")) for m in messages)
        if "previous_png_b64" in serialized or "iVBORw0KGgo" in serialized:
            raise AssertionError("Raw image artifact leaked into Gemini messages!")
        if idx == 0:
            return AIMessage(content="", tool_calls=[
                {"id": "t1", "name": "image_quality_tool", "args": {}},
                {"id": "t2", "name": "image_preprocessing_tool", "args": {}},
                {"id": "t3", "name": "visual_feature_analysis_tool", "args": {}},
            ])
        if idx == 1:
            return AIMessage(content="", tool_calls=[
                {"id": "t4", "name": "historical_record_retrieval_tool", "args": {}},
                {"id": "t5", "name": "lesion_image_comparison_tool", "args": {}},
            ])
        if idx == 2:
            return AIMessage(content="", tool_calls=[
                {"id": "t6", "name": "safety_validation_tool", "args": {}},
                {"id": "t7", "name": "report_generation_tool", "args": {}},
            ])
        return AIMessage(content="Educational summary: quality, authorized history, longitudinal comparison, and safety checks completed. Consult a dermatologist for medical evaluation.")

class ScriptedModel:
    def bind_tools(self, tools):
        assert len(tools) == 7, f"Expected 7 tools, got {len(tools)}"
        return ScriptedBound()

settings = load_settings({
    "ENVIRONMENT": "test",
    "GEMINI_API_KEY": "scripted-test-key-not-live",
    "GEMINI_MODEL": "gemini-2.5-flash",
    "ALLOWED_ORIGINS": "http://localhost:5000",
    "STORAGE_TYPE": "local",
    "STORAGE_LOCAL_DIR": sys.argv[2],
    "INTERNAL_SERVICE_TOKEN": sys.argv[3],
    "LOG_LEVEL": "ERROR",
    "REQUEST_TIMEOUT_SECONDS": "30",
}, env_file=None)

app = create_app(settings=settings)
app.state.agent_graph = build_lesion_analysis_graph(ScriptedModel())

uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]), log_level="error")
`;

  return spawn(PYTHON_BIN, ['-c', bootstrapCode, String(port), storageDir, token], {
    cwd: AGENT_SERVICE_DIR,
    stdio: 'pipe',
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
    return String(doc[key]) === String(value);
  });
}

function makeStores() {
  let seq = 1;
  const oid = () => `907f1f77bcf86cd79943${String(seq++).padStart(4, '0')}`;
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
      return makeQueryChain(col.find((d) => matchesQuery(d, q)) ?? null);
    },
    find(q) {
      return makeQueryChain(col.filter((d) => matchesQuery(d, q)));
    },
    async findOneAndUpdate(q, update = {}, opts = {}) {
      const doc = col.find((d) => matchesQuery(d, q));
      if (!doc) return null;
      const before = structuredClone(doc);
      if (update.$set) for (const [k, v] of Object.entries(update.$set)) doc[k] = structuredClone(v);
      if (update.$inc) for (const [k, v] of Object.entries(update.$inc)) doc[k] = (doc[k] || 0) + v;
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
      const idx = col.findIndex((d) => matchesQuery(d, q));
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

describe('H3 real Node-to-Python HTTP integration (Express -> agentClient -> FastAPI -> LangGraph)', () => {
  let tmpDir;
  let pyProc;
  let pyBaseUrl;
  let pyStderr = '';
  let prevBuffer;
  let currBuffer;
  let poorBuffer;
  let sharpABuffer;
  let sharpBBuffer;
  let stores;
  let storageService;
  let env;
  let app;
  let cookieA;
  let cookieB;

  before(async () => {
    tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'dermaguard-h3-e2e-'));
    await generateTestImages(PYTHON_BIN, tmpDir);
    prevBuffer = await fs.readFile(path.join(tmpDir, 'prev.png'));
    currBuffer = await fs.readFile(path.join(tmpDir, 'curr.png'));
    poorBuffer = await fs.readFile(path.join(tmpDir, 'poor.png'));
    sharpABuffer = await fs.readFile(path.join(tmpDir, 'sharp_a.png'));
    sharpBBuffer = await fs.readFile(path.join(tmpDir, 'sharp_b.png'));

    const port = await getFreePort();
    pyBaseUrl = `http://127.0.0.1:${port}`;
    pyProc = startPythonTestServer({
      port,
      storageDir: path.join(tmpDir, 'py-storage'),
      token: INTERNAL_TOKEN,
    });
    pyProc.stderr.on('data', (chunk) => {
      pyStderr += chunk.toString();
    });

    await waitForHealth(pyBaseUrl);

    env = loadEnv({
      NODE_ENV: 'test',
      PORT: '5000',
      MONGODB_URI: 'mongodb://localhost:27017/skin_lesion_agent_test',
      JWT_SECRET: 'test_h3_e2e_jwt_secret_key_long_enough',
      FRONTEND_URL: 'http://localhost:5173',
      AGENT_SERVICE_URL: pyBaseUrl,
      STORAGE_LOCAL_DIR: path.join(tmpDir, 'node-storage'),
      INTERNAL_SERVICE_TOKEN: INTERNAL_TOKEN,
      AGENT_SERVICE_TIMEOUT_MS: '30000',
      LOG_LEVEL: 'error',
    });

    stores = makeStores();
    storageService = createImageStorageService({ baseDir: env.storageLocalDir });
    const realAgentClient = createAgentClient({
      baseUrl: pyBaseUrl,
      internalServiceToken: INTERNAL_TOKEN,
      timeoutMs: 30000,
      maxUploadBytes: env.maxUploadBytes,
    });
    const lesionService = createLesionService(env, {
      ...stores,
      storageService,
      agentClient: realAgentClient,
    });

    const now = new Date('2026-01-01T00:00:00.000Z');
    const users = new Map([
      [USER_A_ID, { _id: USER_A_ID, name: 'Alice', email: 'alice@example.com', createdAt: now, updatedAt: now }],
      [USER_B_ID, { _id: USER_B_ID, name: 'Bob', email: 'bob@example.com', createdAt: now, updatedAt: now }],
    ]);
    cookieA = `${AUTH_COOKIE_NAME}=${signAuthToken({
      subject: USER_A_ID,
      jwtSecret: env.jwtSecret,
      expiresInMs: env.cookie.maxAgeMs,
    })}`;
    cookieB = `${AUTH_COOKIE_NAME}=${signAuthToken({
      subject: USER_B_ID,
      jwtSecret: env.jwtSecret,
      expiresInMs: env.cookie.maxAgeMs,
    })}`;

    app = createApp({
      env,
      rateLimiter: (_req, _res, next) => next(),
      authDeps: {
        UserModel: {
          findById(id) {
            return { select: () => ({ lean: () => Promise.resolve(users.get(String(id)) ?? null) }) };
          },
        },
      },
      lesionDeps: { lesionService },
    });
  });

  after(async () => {
    try {
      if (pyProc && !pyProc.killed) {
        pyProc.kill('SIGTERM');
        await new Promise((resolve) => {
          pyProc.once('close', resolve);
          setTimeout(() => {
            if (!pyProc.killed) pyProc.kill('SIGKILL');
            resolve();
          }, 3000);
        });
      }
    } finally {
      if (tmpDir) {
        await fs.rm(tmpDir, { recursive: true, force: true });
      }
    }
  });

  it('executes full Express -> agentClient -> FastAPI /agent/analyze -> LangGraph (7 tools) pipeline over HTTP', async () => {
    // 1. Create lesion with baseline image via real Express + Python /api/v1/images/* endpoints
    const createRes = await supertest(app)
      .post('/api/lesions')
      .set('Cookie', cookieA)
      .field('name', 'Real HTTP Forearm Lesion')
      .field('notes', 'Baseline capture')
      .attach('image', prevBuffer, { filename: 'prev.png', contentType: 'image/png' });

    assert.equal(createRes.status, 201, `Create failed: ${JSON.stringify(createRes.body)} ${pyStderr}`);
    const lesionId = createRes.body.data.lesion.lesionId;
    const prevRecordId = createRes.body.data.initialRecord.recordId;

    // 2. Add follow-up image to same lesion
    const addRes = await supertest(app)
      .post(`/api/lesions/${lesionId}/records`)
      .set('Cookie', cookieA)
      .field('notes', 'Follow-up capture')
      .attach('image', currBuffer, { filename: 'curr.png', contentType: 'image/png' });

    assert.equal(addRes.status, 201, `Add record failed: ${JSON.stringify(addRes.body)}`);
    const currRecordId = addRes.body.data.record.recordId;

    // Backdate baseline so chronological order is strictly earlier
    const rec1 = stores.records.find((r) => r.recordId === prevRecordId);
    rec1.uploadTimestamp = new Date('2026-01-01T10:00:00.000Z');
    const rec2 = stores.records.find((r) => r.recordId === currRecordId);
    rec2.uploadTimestamp = new Date('2026-02-01T10:00:00.000Z');

    // Add a cross-user record directly into store to verify history query scoping never leaks it
    await stores.LesionRecordModel.create({
      userId: USER_B_ID,
      lesionId,
      lesionRef: stores.lesions[0]._id,
      recordId: 'rec_user_b_secret',
      imageReference: rec1.imageReference,
      uploadTimestamp: new Date('2026-01-15T10:00:00.000Z'),
      notes: 'SECRET USER B NOTE',
      isOriginal: false,
      imageValidationStatus: 'validated',
    });

    // 3. Call the new authenticated H3 Express endpoint over real HTTP to FastAPI
    const analyzeRes = await supertest(app)
      .post(`/api/lesions/${lesionId}/records/${currRecordId}/analyze`)
      .set('Cookie', cookieA)
      .send({ previousRecordId: prevRecordId, confirmSameLesion: true });

    assert.equal(
      analyzeRes.status,
      200,
      `Analyze failed: ${JSON.stringify(analyzeRes.body)} ${pyStderr}`,
    );
    assert.equal(analyzeRes.body.success, true);

    const analysis = analyzeRes.body.data.analysis;
    assert.equal(analysis.lesionId, lesionId);
    assert.equal(analysis.previousRecordId, prevRecordId);
    assert.equal(analysis.currentRecordId, currRecordId);
    assert.equal(analysis.userConfirmedSameLesion, true);
    assert.ok(['completed', 'completed_with_warnings'].includes(analysis.completionStatus));

    // All 7 LangGraph tools executed
    assert.deepEqual(
      new Set(analysis.toolsExecuted),
      new Set([
        'image_quality_tool',
        'image_preprocessing_tool',
        'visual_feature_analysis_tool',
        'historical_record_retrieval_tool',
        'lesion_image_comparison_tool',
        'safety_validation_tool',
        'report_generation_tool',
      ]),
    );

    // Authorized history scoped strictly to User A and this lesion
    assert.equal(analysis.historicalRecords.status, 'available');
    assert.equal(analysis.historicalRecords.lesion_id, lesionId);
    const returnedRecordIds = analysis.historicalRecords.records.map((r) => r.record_id).sort();
    assert.deepEqual(returnedRecordIds, [prevRecordId, currRecordId].sort());
    assert.ok(!JSON.stringify(analysis).includes('rec_user_b_secret'));
    assert.ok(!JSON.stringify(analysis).includes('SECRET USER B NOTE'));

    // Longitudinal comparison ran against the explicitly selected previous image
    assert.equal(analysis.lesionComparison.status, 'available');
    assert.equal(analysis.lesionComparison.reference_source, 'longitudinal_same_lesion');
    assert.equal(analysis.lesionComparison.lesion_id, lesionId);
    assert.equal(analysis.lesionComparison.previous_record_id, prevRecordId);
    assert.equal(analysis.lesionComparison.current_record_id, currRecordId);

    // Safety validation passed & disclaimer present; no internal secrets/artifacts leaked
    assert.equal(analysis.safetyValidation.passed, true);
    assert.ok(analysis.disclaimer.includes('NOT a medical device'));
    const rawJson = JSON.stringify(analyzeRes.body);
    assert.ok(!rawJson.includes(INTERNAL_TOKEN));
    assert.ok(!rawJson.includes('previous_png_b64'));
    assert.ok(!rawJson.includes(pyBaseUrl));
    assert.ok(!rawJson.includes('storageKey'));
  });

  it('propagates internal Python service token failure safely as 503 AGENT_SERVICE_AUTH_FAILED', async () => {
    const badAuthClient = createAgentClient({
      baseUrl: pyBaseUrl,
      internalServiceToken: 'wrong-shared-secret',
      timeoutMs: 10000,
    });
    const badLesionService = createLesionService(env, {
      ...stores,
      storageService,
      agentClient: badAuthClient,
    });
    const now = new Date('2026-01-01T00:00:00.000Z');
    const badApp = createApp({
      env,
      rateLimiter: (_req, _res, next) => next(),
      authDeps: {
        UserModel: {
          findById(id) {
            return {
              select: () => ({
                lean: () =>
                  Promise.resolve({
                    _id: String(id),
                    name: 'Alice',
                    email: 'alice@example.com',
                    createdAt: now,
                    updatedAt: now,
                  }),
              }),
            };
          },
        },
      },
      lesionDeps: { lesionService: badLesionService },
    });

    const lesionId = stores.lesions[0].lesionId;
    const userARecords = stores.records
      .filter((r) => r.userId === USER_A_ID && r.lesionId === lesionId)
      .sort((a, b) => new Date(a.uploadTimestamp) - new Date(b.uploadTimestamp));
    const prevRecordId = userARecords[0].recordId;
    const currRecordId = userARecords[1].recordId;

    const res = await supertest(badApp)
      .post(`/api/lesions/${lesionId}/records/${currRecordId}/analyze`)
      .set('Cookie', cookieA)
      .send({ previousRecordId: prevRecordId, confirmSameLesion: true });

    assert.equal(res.status, 503);
    assert.equal(res.body.error.code, 'AGENT_SERVICE_AUTH_FAILED');
    assert.ok(!JSON.stringify(res.body).includes('wrong-shared-secret'));
  });

  it('L-New-1: isolates concurrent /analyze requests from two users over real TCP', async () => {
    const createB1 = await supertest(app)
      .post('/api/lesions')
      .set('Cookie', cookieB)
      .field('name', 'User B Concurrent Lesion')
      .field('notes', 'USER_B_ONLY_BASELINE_NOTE')
      .attach('image', prevBuffer, { filename: 'b_prev.png', contentType: 'image/png' });
    assert.equal(createB1.status, 201);
    const lesionB = createB1.body.data.lesion.lesionId;
    const prevB = createB1.body.data.initialRecord.recordId;

    const addB2 = await supertest(app)
      .post(`/api/lesions/${lesionB}/records`)
      .set('Cookie', cookieB)
      .field('notes', 'USER_B_ONLY_FOLLOWUP_NOTE')
      .attach('image', currBuffer, { filename: 'b_curr.png', contentType: 'image/png' });
    assert.equal(addB2.status, 201);
    const currB = addB2.body.data.record.recordId;
    stores.records.find((r) => r.recordId === prevB).uploadTimestamp = new Date('2026-01-01T10:00:00.000Z');
    stores.records.find((r) => r.recordId === currB).uploadTimestamp = new Date('2026-02-01T10:00:00.000Z');

    const lesionA = stores.lesions.find((l) => l.userId === USER_A_ID).lesionId;
    const recsA = stores.records
      .filter((r) => r.userId === USER_A_ID && r.lesionId === lesionA)
      .sort((a, b) => new Date(a.uploadTimestamp) - new Date(b.uploadTimestamp));
    const prevA = recsA[0].recordId;
    const currA = recsA[1].recordId;

    const [resA, resB] = await Promise.all([
      supertest(app)
        .post(`/api/lesions/${lesionA}/records/${currA}/analyze`)
        .set('Cookie', cookieA)
        .send({ previousRecordId: prevA, confirmSameLesion: true }),
      supertest(app)
        .post(`/api/lesions/${lesionB}/records/${currB}/analyze`)
        .set('Cookie', cookieB)
        .send({ previousRecordId: prevB, confirmSameLesion: true }),
    ]);

    assert.equal(resA.status, 200);
    assert.equal(resB.status, 200);
    const jsonA = JSON.stringify(resA.body);
    const jsonB = JSON.stringify(resB.body);
    assert.ok(!jsonA.includes('USER_B_ONLY_BASELINE_NOTE'));
    assert.ok(!jsonA.includes(lesionB));
    assert.ok(jsonB.includes('USER_B_ONLY_BASELINE_NOTE'));
    assert.ok(!jsonB.includes(lesionA));
  });

  it('L-New-1: blocks downstream features and comparison on poor-quality upload over real TCP', async () => {
    const createRes = await supertest(app)
      .post('/api/lesions')
      .set('Cookie', cookieA)
      .field('name', 'Poor Quality TCP Lesion')
      .attach('image', prevBuffer, { filename: 'ok.png', contentType: 'image/png' });
    assert.equal(createRes.status, 201);
    const lesionId = createRes.body.data.lesion.lesionId;
    const prevId = createRes.body.data.initialRecord.recordId;

    const addPoor = await supertest(app)
      .post(`/api/lesions/${lesionId}/records`)
      .set('Cookie', cookieA)
      .attach('image', poorBuffer, { filename: 'poor.png', contentType: 'image/png' });
    assert.equal(addPoor.status, 201);
    const currPoorId = addPoor.body.data.record.recordId;
    stores.records.find((r) => r.recordId === prevId).uploadTimestamp = new Date('2026-01-01T00:00:00.000Z');
    stores.records.find((r) => r.recordId === currPoorId).uploadTimestamp = new Date('2026-02-01T00:00:00.000Z');

    const res = await supertest(app)
      .post(`/api/lesions/${lesionId}/records/${currPoorId}/analyze`)
      .set('Cookie', cookieA)
      .send({ previousRecordId: prevId, confirmSameLesion: true });

    assert.equal(res.status, 200, JSON.stringify(res.body));
    const analysis = res.body.data.analysis;
    assert.equal(analysis.completionStatus, 'quality_insufficient');
    assert.equal(analysis.visualFeatures, null);
    assert.equal(analysis.lesionComparison.status, 'blocked');
    assert.equal(analysis.lesionComparison.lesion_id, lesionId);
    assert.equal(analysis.lesionComparison.previous_record_id, prevId);
    assert.equal(analysis.lesionComparison.current_record_id, currPoorId);
  });

  it('L-New-1: produces unreliable comparison without fabricated metrics when alignment fails over real TCP', async () => {
    const createRes = await supertest(app)
      .post('/api/lesions')
      .set('Cookie', cookieA)
      .field('name', 'Failed Alignment TCP Lesion')
      .attach('image', sharpABuffer, { filename: 'sharp_a.png', contentType: 'image/png' });
    assert.equal(createRes.status, 201);
    const lesionId = createRes.body.data.lesion.lesionId;
    const prevId = createRes.body.data.initialRecord.recordId;

    const addB = await supertest(app)
      .post(`/api/lesions/${lesionId}/records`)
      .set('Cookie', cookieA)
      .attach('image', sharpBBuffer, { filename: 'sharp_b.png', contentType: 'image/png' });
    assert.equal(addB.status, 201);
    const currId = addB.body.data.record.recordId;
    stores.records.find((r) => r.recordId === prevId).uploadTimestamp = new Date('2026-01-01T00:00:00.000Z');
    stores.records.find((r) => r.recordId === currId).uploadTimestamp = new Date('2026-02-01T00:00:00.000Z');

    const res = await supertest(app)
      .post(`/api/lesions/${lesionId}/records/${currId}/analyze`)
      .set('Cookie', cookieA)
      .send({ previousRecordId: prevId, confirmSameLesion: true });

    assert.equal(res.status, 200, JSON.stringify(res.body));
    const cmp = res.body.data.analysis.lesionComparison;
    assert.equal(cmp.status, 'available');
    assert.equal(cmp.reliability, 'unreliable');
    assert.equal(cmp.longitudinal_details.alignment.is_reliable, false);
    assert.equal(
      cmp.longitudinal_details.detected_differences.color_difference.normalized_difference_mean_delta_e,
      null,
    );
    assert.equal(
      cmp.longitudinal_details.detected_differences.color_difference.lighting_compensation_applied,
      false,
    );
    assert.equal(
      cmp.longitudinal_details.detected_differences.shape_boundary_difference.mask_iou_after_alignment,
      null,
    );
  });
});
