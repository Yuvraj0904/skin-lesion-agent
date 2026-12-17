import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import bcrypt from 'bcryptjs';
import request from 'supertest';
import { createApp } from '../src/app.js';
import { loadEnv } from '../src/config/env.js';
import { createStrictRateLimiter } from '../src/middleware/rateLimiter.js';
import { BCRYPT_SALT_ROUNDS, User } from '../src/models/user.model.js';
import { registerUser } from '../src/services/auth.service.js';
import { ApiError } from '../src/utils/ApiError.js';
import { validateRegisterBody } from '../src/validators/auth.validator.js';

function createTestEnv(overrides = {}) {
  return loadEnv({
    NODE_ENV: 'test',
    PORT: '5055',
    MONGODB_URI: 'mongodb://localhost:27017/skin_lesion_agent_test',
    JWT_SECRET: 'local_dev_test_key_987654321',
    FRONTEND_URL: 'http://localhost:5173',
    AGENT_SERVICE_URL: 'http://localhost:8000',
    LOG_LEVEL: 'debug',
    AUTH_RATE_LIMIT_MAX_REQUESTS: '10',
    ...overrides,
  });
}

function createSpyLogger() {
  const entries = [];
  return {
    entries,
    debug(message, meta) {
      entries.push({ level: 'debug', message, meta });
    },
    info(message, meta) {
      entries.push({ level: 'info', message, meta });
    },
    warn(message, meta) {
      entries.push({ level: 'warn', message, meta });
    },
    error(message, meta) {
      entries.push({ level: 'error', message, meta });
    },
  };
}

function withStubbedUserCollection(handlers, fn) {
  const original = {
    insertOne: User.collection.insertOne,
    findOne: User.collection.findOne,
  };

  if (handlers.insertOne) {
    User.collection.insertOne = handlers.insertOne;
  }
  if (handlers.findOne) {
    User.collection.findOne = handlers.findOne;
  }

  return Promise.resolve()
    .then(fn)
    .finally(() => {
      User.collection.insertOne = original.insertOne;
      User.collection.findOne = original.findOne;
    });
}

describe('User Registration API — POST /api/auth/register (Phase 2.3)', () => {
  it('1. registers a valid user, returns 201 with safe fields, and never sets auth cookies or tokens', async () => {
    const logger = createSpyLogger();
    const env = createTestEnv();
    const app = createApp({ env, logger });
    const insertedDocs = [];

    await withStubbedUserCollection(
      {
        findOne: async () => null,
        insertOne: async (doc) => {
          insertedDocs.push(doc);
          return { acknowledged: true, insertedId: doc._id };
        },
      },
      async () => {
        const plaintextPassword = 'StrongPassword123!';
        const res = await request(app)
          .post('/api/auth/register')
          .send({
            name: '  Dr. Alice Smith  ',
            email: '  Alice.Smith@Example.COM  ',
            password: plaintextPassword,
          })
          .expect(201);

        assert.equal(res.body.success, true);
        assert.equal(res.body.message, 'User registered successfully.');
        assert.ok(res.body.data.user);
        assert.equal(typeof res.body.data.user.id, 'string');
        assert.ok(res.body.data.user.id.length > 0);
        assert.equal(res.body.data.user.name, 'Dr. Alice Smith');
        assert.equal(res.body.data.user.email, 'alice.smith@example.com');
        assert.ok(res.body.data.user.createdAt);
        assert.ok(res.body.data.user.updatedAt);

        // Must not log the user in automatically (no JWT or auth cookie)
        assert.equal(res.headers['set-cookie'], undefined);
        assert.equal(res.body.data.token, undefined);
        assert.equal(res.body.data.accessToken, undefined);
        assert.equal(res.body.data.refreshToken, undefined);

        // Security headers remain enforced
        assert.equal(res.headers['x-content-type-options'], 'nosniff');
        assert.ok(res.headers['x-request-id']);

        assert.equal(insertedDocs.length, 1);
        assert.equal(insertedDocs[0].name, 'Dr. Alice Smith');
        assert.equal(insertedDocs[0].email, 'alice.smith@example.com');
        assert.equal(JSON.stringify(logger.entries).includes(plaintextPassword), false);
      },
    );
  });

  it('2. rejects missing fields before any database call', async () => {
    const logger = createSpyLogger();
    const app = createApp({ env: createTestEnv(), logger });
    let dbCalled = false;

    await withStubbedUserCollection(
      {
        findOne: async () => {
          dbCalled = true;
          return null;
        },
        insertOne: async () => {
          dbCalled = true;
          return { acknowledged: true };
        },
      },
      async () => {
        const res = await request(app).post('/api/auth/register').send({}).expect(400);

        assert.equal(res.body.success, false);
        assert.equal(res.body.error.code, 'VALIDATION_ERROR');
        assert.deepEqual(
          res.body.error.details.map((d) => d.field).sort(),
          ['email', 'name', 'password'],
        );
        assert.equal(dbCalled, false);
      },
    );
  });

  it('3. rejects invalid field types including null, numbers, arrays, and NoSQL operator objects', async () => {
    const logger = createSpyLogger();
    const app = createApp({ env: createTestEnv(), logger });
    let dbCalled = false;

    await withStubbedUserCollection(
      {
        findOne: async () => {
          dbCalled = true;
          return null;
        },
      },
      async () => {
        const invalidPayloads = [
          { name: 123, email: 'alice@example.com', password: 'ValidPassword123!' },
          { name: null, email: null, password: null },
          { name: ['Alice'], email: { $ne: '' }, password: { $gt: '' } },
          ['Alice', 'alice@example.com', 'ValidPassword123!'],
          // Top-level NoSQL operator and dotted keys must be rejected over HTTP, not silently stripped
          { name: 'Alice', email: 'alice@example.com', password: 'ValidPassword123!', $where: '1 == 1' },
          { name: 'Alice', email: 'alice@example.com', password: 'ValidPassword123!', 'user.role': 'admin' },
        ];

        for (const payload of invalidPayloads) {
          const res = await request(app)
            .post('/api/auth/register')
            .send(payload)
            .expect(400);

          assert.equal(res.body.success, false);
          assert.equal(res.body.error.code, 'VALIDATION_ERROR');
        }

        // Prototype-pollution keys sent via raw JSON over HTTP must be rejected safely
        const protoRes = await request(app)
          .post('/api/auth/register')
          .set('Content-Type', 'application/json')
          .send('{"name":"Alice","email":"alice@example.com","password":"ValidPassword123!","__proto__":{"isAdmin":true}}')
          .expect(400);
        assert.equal(protoRes.body.error.code, 'VALIDATION_ERROR');
        assert.equal(({}).isAdmin, undefined);

        // Direct validator check for raw operator keys prior to middleware stripping
        const directErrors = validateRegisterBody({
          name: 'Alice',
          email: 'alice@example.com',
          password: 'ValidPassword123!',
          $where: '1 == 1',
        });
        assert.ok(directErrors.length > 0);

        // Direct service call defensive type validation
        await assert.rejects(
          () => registerUser({ name: null, email: 'alice@example.com', password: 'ValidPassword123!' }),
          (err) => err instanceof ApiError && err.statusCode === 400 && err.code === 'VALIDATION_ERROR',
        );
        assert.equal(dbCalled, false);
      },
    );
  });

  it('4. rejects empty and whitespace-only values without leaking submitted password', async () => {
    const logger = createSpyLogger();
    const app = createApp({ env: createTestEnv(), logger });
    const whitespacePassword = '          ';

    const res = await request(app)
      .post('/api/auth/register')
      .send({
        name: '   ',
        email: '',
        password: whitespacePassword,
      })
      .expect(400);

    assert.equal(res.body.success, false);
    assert.equal(res.body.error.code, 'VALIDATION_ERROR');
    assert.deepEqual(
      res.body.error.details.map((d) => d.field).sort(),
      ['email', 'name', 'password'],
    );
    assert.equal(JSON.stringify(res.body).includes(whitespacePassword), false);
    assert.equal(JSON.stringify(logger.entries).includes(whitespacePassword), false);
  });

  it('5. rejects malformed email addresses', async () => {
    const app = createApp({ env: createTestEnv(), logger: createSpyLogger() });
    const invalidEmails = [
      'plainaddress',
      'user@localhost',
      'user..name@example.com',
      'user name@example.com',
      'user@-example.com',
      'user@123.456',
    ];

    for (const email of invalidEmails) {
      const res = await request(app)
        .post('/api/auth/register')
        .send({
          name: 'Alice Smith',
          email,
          password: 'ValidPassword123!',
        })
        .expect(400);

      assert.equal(res.body.error.code, 'VALIDATION_ERROR');
      assert.equal(res.body.error.details[0].field, 'email');
    }
  });

  it('6. rejects invalid names (too short, too long, control characters)', async () => {
    const app = createApp({ env: createTestEnv(), logger: createSpyLogger() });

    for (const badName of [' A ', 'A'.repeat(101), 'Alice\nSmith']) {
      const res = await request(app)
        .post('/api/auth/register')
        .send({
          name: badName,
          email: 'alice@example.com',
          password: 'ValidPassword123!',
        })
        .expect(400);

      assert.equal(res.body.error.code, 'VALIDATION_ERROR');
      assert.equal(res.body.error.details[0].field, 'name');
    }
  });

  it('7. rejects invalid passwords (too short, >72 chars/bytes, null bytes) without echoing them', async () => {
    const logger = createSpyLogger();
    const app = createApp({ env: createTestEnv(), logger });
    const badPasswords = ['Short1!', 'X'.repeat(73), '🔒'.repeat(20), 'Pass\0word123!'];

    for (const password of badPasswords) {
      const res = await request(app)
        .post('/api/auth/register')
        .send({
          name: 'Alice Smith',
          email: 'alice@example.com',
          password,
        })
        .expect(400);

      assert.equal(res.body.error.code, 'VALIDATION_ERROR');
      assert.equal(res.body.error.details[0].field, 'password');
      assert.equal(JSON.stringify(res.body).includes(password), false);
      assert.equal(JSON.stringify(logger.entries).includes(password), false);
    }
  });

  it('8. normalizes email consistently across pre-check lookup, persistence, and response', async () => {
    const app = createApp({ env: createTestEnv(), logger: createSpyLogger() });
    const lookupCalls = [];
    const insertedDocs = [];

    await withStubbedUserCollection(
      {
        findOne: async (filter, options) => {
          lookupCalls.push({ filter, projection: options?.projection });
          return null;
        },
        insertOne: async (doc) => {
          insertedDocs.push(doc);
          return { acknowledged: true, insertedId: doc._id };
        },
      },
      async () => {
        const res = await request(app)
          .post('/api/auth/register')
          .send({
            name: 'Alice Smith',
            email: '  Alice.Smith+Derm.V2@Sub.Example.COM  ',
            password: 'ValidPassword123!',
          })
          .expect(201);

        assert.deepEqual(lookupCalls, [
          {
            filter: { email: 'alice.smith+derm.v2@sub.example.com' },
            projection: { _id: 1 },
          },
        ]);
        assert.equal(insertedDocs[0].email, 'alice.smith+derm.v2@sub.example.com');
        assert.equal(res.body.data.user.email, 'alice.smith+derm.v2@sub.example.com');
      },
    );
  });

  it('9. returns 409 Conflict when duplicate normalized email is detected by pre-check', async () => {
    const app = createApp({ env: createTestEnv(), logger: createSpyLogger() });
    let insertCalled = false;

    await withStubbedUserCollection(
      {
        findOne: async (filter) => {
          if (filter.email === 'alice@example.com') {
            return { _id: 'existing-user-id' };
          }
          return null;
        },
        insertOne: async () => {
          insertCalled = true;
          return { acknowledged: true };
        },
      },
      async () => {
        const res = await request(app)
          .post('/api/auth/register')
          .send({
            name: 'Alice Smith',
            email: 'ALICE@Example.COM',
            password: 'ValidPassword123!',
          })
          .expect(409);

        assert.equal(res.body.success, false);
        assert.equal(res.body.error.code, 'EMAIL_ALREADY_EXISTS');
        assert.equal(res.body.error.message, 'An account with this email address already exists.');
        assert.equal(res.body.error.stack, undefined);
        assert.equal(insertCalled, false);
      },
    );
  });

  it('10. handles concurrent MongoDB E11000 duplicate-key race condition with safe 409 Conflict', async () => {
    const logger = createSpyLogger();
    const app = createApp({ env: createTestEnv(), logger });

    let dupCode = 11000;
    await withStubbedUserCollection(
      {
        findOne: async () => null,
        insertOne: async () => {
          const dupError = new Error(
            'E11000 duplicate key error collection: skin_lesion_agent.users index: idx_users_email_unique dup key: { email: "race@example.com" }',
          );
          dupError.name = 'MongoServerError';
          dupError.code = dupCode;
          dupError.keyPattern = { email: 1 };
          dupError.keyValue = { email: 'race@example.com' };
          throw dupError;
        },
      },
      async () => {
        for (const code of [11000, 11001]) {
          dupCode = code;
          const res = await request(app)
            .post('/api/auth/register')
            .send({
              name: 'Race User',
              email: 'race@example.com',
              password: 'ValidPassword123!',
            })
            .expect(409);

          assert.equal(res.body.success, false);
          assert.equal(res.body.error.code, 'EMAIL_ALREADY_EXISTS');
          assert.equal(res.body.error.message, 'An account with this email address already exists.');
          assert.equal(JSON.stringify(res.body).includes('E11000'), false);
          assert.equal(JSON.stringify(res.body).includes('idx_users_email_unique'), false);
          assert.equal(res.body.error.stack, undefined);
        }
      },
    );
  });

  it('11. hashes password exactly once through the User model pre-save hook', async () => {
    const app = createApp({ env: createTestEnv(), logger: createSpyLogger() });
    const insertedDocs = [];

    await withStubbedUserCollection(
      {
        findOne: async () => null,
        insertOne: async (doc) => {
          insertedDocs.push(doc);
          return { acknowledged: true, insertedId: doc._id };
        },
      },
      async () => {
        // Leading/trailing spaces must be preserved in password (never trimmed)
        const plaintext = '  KeepSpacesPassword123!  ';
        await request(app)
          .post('/api/auth/register')
          .send({
            name: 'Alice Smith',
            email: 'alice@example.com',
            password: plaintext,
          })
          .expect(201);

        assert.equal(insertedDocs.length, 1);
        const storedHash = insertedDocs[0].password;
        assert.notEqual(storedHash, plaintext);
        assert.equal(bcrypt.getRounds(storedHash), BCRYPT_SALT_ROUNDS);
        assert.equal(await bcrypt.compare(plaintext, storedHash), true);
      },
    );
  });

  it('12. excludes password and hash from HTTP response and logs', async () => {
    const logger = createSpyLogger();
    const app = createApp({ env: createTestEnv(), logger });
    let capturedHash = null;

    await withStubbedUserCollection(
      {
        findOne: async () => null,
        insertOne: async (doc) => {
          capturedHash = doc.password;
          return { acknowledged: true, insertedId: doc._id };
        },
      },
      async () => {
        const plaintext = 'SuperSecretPassword99!';
        const res = await request(app)
          .post('/api/auth/register')
          .send({
            name: 'Alice Smith',
            email: 'alice@example.com',
            password: plaintext,
          })
          .expect(201);

        const serializedBody = JSON.stringify(res.body);
        const serializedLogs = JSON.stringify(logger.entries);

        assert.equal(Object.hasOwn(res.body.data.user, 'password'), false);
        assert.equal(serializedBody.includes('password'), false);
        assert.equal(serializedBody.includes(plaintext), false);
        assert.equal(serializedBody.includes(capturedHash), false);
        assert.equal(serializedLogs.includes(plaintext), false);
        assert.equal(serializedLogs.includes(capturedHash), false);
      },
    );
  });

  it('13. rejects unexpected properties such as role, _id, or isAdmin and unexpected query params', async () => {
    const app = createApp({ env: createTestEnv(), logger: createSpyLogger() });
    let dbCalled = false;

    await withStubbedUserCollection(
      {
        findOne: async () => {
          dbCalled = true;
          return null;
        },
      },
      async () => {
        const res = await request(app)
          .post('/api/auth/register')
          .send({
            name: 'Alice Smith',
            email: 'alice@example.com',
            password: 'ValidPassword123!',
            role: 'admin',
            _id: '507f1f77bcf86cd799439011',
          })
          .expect(400);

        assert.equal(res.body.success, false);
        assert.equal(res.body.error.code, 'VALIDATION_ERROR');
        assert.deepEqual(
          res.body.error.details.map((d) => d.field).sort(),
          ['_id', 'role'],
        );

        await request(app)
          .post('/api/auth/register?admin=true')
          .send({
            name: 'Alice Smith',
            email: 'alice@example.com',
            password: 'ValidPassword123!',
          })
          .expect(400);

        assert.equal(dbCalled, false);
      },
    );
  });

  it('14. returns safe error responses on DB failures, malformed JSON, and oversized payloads', async () => {
    const logger = createSpyLogger();
    const app = createApp({ env: createTestEnv(), logger });
    const secretUri = 'mongodb+srv://svc:SuperSecretDbPass@cluster0.mongodb.net/skin_lesion_agent';
    const userPassword = 'UserPlaintextSecret1!';

    await withStubbedUserCollection(
      {
        findOne: async () => {
          const dbError = new Error(`Topology closed for ${secretUri}`);
          dbError.name = 'MongoNetworkError';
          dbError.stack = `MongoNetworkError: ${secretUri}\n    at Server.select`;
          throw dbError;
        },
      },
      async () => {
        const res = await request(app)
          .post('/api/auth/register')
          .send({
            name: 'Alice Smith',
            email: 'alice@example.com',
            password: userPassword,
          })
          .expect(500);

        assert.equal(res.body.success, false);
        assert.equal(res.body.error.code, 'INTERNAL_ERROR');
        assert.equal(res.body.error.message, 'An unexpected internal server error occurred.');
        assert.equal(res.body.error.stack, undefined);
        assert.equal(JSON.stringify(res.body).includes('SuperSecretDbPass'), false);
        assert.equal(JSON.stringify(res.body).includes('MongoNetworkError'), false);
        assert.equal(JSON.stringify(res.body).includes(userPassword), false);
        assert.equal(JSON.stringify(logger.entries).includes(userPassword), false);
      },
    );

    // Unrelated non-duplicate insert error must remain 500, never misclassified as 409
    await withStubbedUserCollection(
      {
        findOne: async () => null,
        insertOne: async () => {
          const writeError = new Error('Interrupted at shutdown');
          writeError.name = 'MongoServerError';
          writeError.code = 11600;
          throw writeError;
        },
      },
      async () => {
        const res = await request(app)
          .post('/api/auth/register')
          .send({
            name: 'Alice Smith',
            email: 'alice@example.com',
            password: userPassword,
          })
          .expect(500);

        assert.equal(res.body.error.code, 'INTERNAL_ERROR');
      },
    );

    // Malformed JSON and oversized (>100kb) payloads fail safely before reaching controller
    const malformedRes = await request(app)
      .post('/api/auth/register')
      .set('Content-Type', 'application/json')
      .send('{"name":"Alice",')
      .expect(400);
    assert.equal(malformedRes.body.error.code, 'INVALID_JSON');

    const oversizedRes = await request(app)
      .post('/api/auth/register')
      .send({
        name: 'Alice',
        email: 'alice@example.com',
        password: 'ValidPassword123!',
        padding: 'x'.repeat(110 * 1024),
      })
      .expect(413);
    assert.equal(oversizedRes.body.error.code, 'PAYLOAD_TOO_LARGE');
  });

  it('15. enforces default strict registration rate limit while keeping existing health endpoints unaffected', async () => {
    const env = createTestEnv({ RATE_LIMIT_MAX_REQUESTS: '50', AUTH_RATE_LIMIT_MAX_REQUESTS: '2' });
    // Deliberately omit authDeps so production createStrictRateLimiter(env) wiring is tested
    const app = createApp({
      env,
      logger: createSpyLogger(),
    });

    await withStubbedUserCollection(
      {
        findOne: async () => null,
        insertOne: async (doc) => ({ acknowledged: true, insertedId: doc._id }),
      },
      async () => {
        await request(app)
          .post('/api/auth/register')
          .send({ name: 'User One', email: 'one@example.com', password: 'ValidPassword123!' })
          .expect(201);

        await request(app)
          .post('/api/auth/register')
          .send({ name: 'User Two', email: 'two@example.com', password: 'ValidPassword123!' })
          .expect(201);

        const limited = await request(app)
          .post('/api/auth/register')
          .send({ name: 'User Three', email: 'three@example.com', password: 'ValidPassword123!' })
          .expect(429);

        assert.equal(limited.body.success, false);
        assert.equal(limited.body.error.code, 'RATE_LIMIT_EXCEEDED');

        // Existing health endpoints remain unaffected by the auth-specific rate limit
        const health = await request(app).get('/api/health').expect(200);
        assert.equal(health.body.success, true);
        assert.equal(health.body.data.service, 'backend');

        const live = await request(app).get('/api/health/live').expect(200);
        assert.equal(live.body.data.status, 'ok');
      },
    );

    // Explicitly verify createStrictRateLimiter override path too
    const customLimiter = createStrictRateLimiter(env, { windowMs: 60000, max: 1 });
    const appWithOverride = createApp({
      env,
      logger: createSpyLogger(),
      authDeps: { rateLimiter: customLimiter },
    });
    await withStubbedUserCollection(
      {
        findOne: async () => null,
        insertOne: async (doc) => ({ acknowledged: true, insertedId: doc._id }),
      },
      async () => {
        await request(appWithOverride)
          .post('/api/auth/register')
          .send({ name: 'User Four', email: 'four@example.com', password: 'ValidPassword123!' })
          .expect(201);
        await request(appWithOverride)
          .post('/api/auth/register')
          .send({ name: 'User Five', email: 'five@example.com', password: 'ValidPassword123!' })
          .expect(429);
      },
    );
  });
});
