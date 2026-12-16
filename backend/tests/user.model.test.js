import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import util from 'node:util';
import bcrypt from 'bcryptjs';
import mongoose from 'mongoose';
import {
  BCRYPT_SALT_ROUNDS,
  USER_CONSTRAINTS,
  User,
  userSchema,
} from '../src/models/user.model.js';
import { ApiResponse } from '../src/utils/ApiResponse.js';
import { redactSensitiveData } from '../src/utils/logger.js';

function withStubbedUserCollection(handlers, fn) {
  const original = {
    insertOne: User.collection.insertOne,
    updateOne: User.collection.updateOne,
    findOne: User.collection.findOne,
    find: User.collection.find,
  };

  if (handlers.insertOne) {
    User.collection.insertOne = handlers.insertOne;
  }
  if (handlers.updateOne) {
    User.collection.updateOne = handlers.updateOne;
  }
  if (handlers.findOne) {
    User.collection.findOne = handlers.findOne;
  }
  if (handlers.find) {
    User.collection.find = handlers.find;
  }

  return Promise.resolve()
    .then(fn)
    .finally(() => {
      User.collection.insertOne = original.insertOne;
      User.collection.updateOne = original.updateOne;
      User.collection.findOne = original.findOne;
      User.collection.find = original.find;
    });
}

describe('User Mongoose Model (Phase 2.2)', () => {
  it('1. creates a valid user document with normalized fields and Mongoose timestamps', async () => {
    const insertedDocs = [];

    await withStubbedUserCollection(
      {
        insertOne: async (doc) => {
          insertedDocs.push(doc);
          return { acknowledged: true, insertedId: doc._id };
        },
      },
      async () => {
        const user = new User({
          name: 'Dr. Alice Smith',
          email: 'Alice.Smith@Example.COM',
          password: 'ValidPassword123!',
          role: 'admin',
        });

        await user.validate();
        await user.save();

        assert.ok(user._id instanceof mongoose.Types.ObjectId);
        assert.equal(user.name, 'Dr. Alice Smith');
        assert.equal(user.email, 'alice.smith@example.com');
        assert.equal(user.get('role'), undefined);
        assert.ok(user.createdAt instanceof Date);
        assert.ok(user.updatedAt instanceof Date);
        assert.equal(insertedDocs.length, 1);
        assert.equal(insertedDocs[0].email, 'alice.smith@example.com');
        assert.equal(insertedDocs[0].name, 'Dr. Alice Smith');
        assert.equal(Object.hasOwn(insertedDocs[0], 'role'), false);

        // Also verify Model.create() runs the same validation, normalization, and hashing
        const created = await User.create({
          name: '  Bob Jones  ',
          email: 'BOB@Example.COM',
          password: 'AnotherValidPassword1!',
        });
        assert.equal(created.name, 'Bob Jones');
        assert.equal(created.email, 'bob@example.com');
        assert.equal(insertedDocs.length, 2);
        assert.notEqual(insertedDocs[1].password, 'AnotherValidPassword1!');
      },
    );
  });

  it('2. rejects missing required fields and empty or whitespace-only values', async () => {
    const emptyUser = new User({});
    await assert.rejects(
      () => emptyUser.validate(),
      (err) => {
        assert.equal(err.name, 'ValidationError');
        assert.equal(err.errors.name.message, 'Name is required.');
        assert.equal(err.errors.email.message, 'Email is required.');
        assert.equal(err.errors.password.message, 'Password is required.');
        return true;
      },
    );

    const whitespaceUser = new User({
      name: '   ',
      email: '   ',
      password: '        ',
    });
    await assert.rejects(
      () => whitespaceUser.validate(),
      (err) => {
        assert.equal(err.name, 'ValidationError');
        assert.equal(err.errors.name.message, 'Name is required.');
        assert.equal(err.errors.email.message, 'Email is required.');
        assert.equal(err.errors.password.message, 'Password cannot be empty or whitespace only.');
        return true;
      },
    );
  });

  it('3. rejects malformed email addresses', async () => {
    const invalidEmails = [
      'plainaddress',
      '@example.com',
      'user@',
      'user@localhost',
      'user@.com',
      'user@domain.',
      'user..name@example.com',
      '.user@example.com',
      'user.@example.com',
      'user name@example.com',
      'user@example..com',
      'user@-example.com',
      'user@123.456',
      'user@a@b.com',
      `${'a'.repeat(65)}@example.com`,
      `${'a'.repeat(245)}@example.com`,
    ];

    for (const badEmail of invalidEmails) {
      const user = new User({
        name: 'Alice Smith',
        email: badEmail,
        password: 'ValidPassword123!',
      });

      await assert.rejects(
        () => user.validate(),
        (err) => {
          assert.equal(err.name, 'ValidationError');
          assert.ok(err.errors.email, `Expected email validation error for "${badEmail}"`);
          return true;
        },
        `Expected malformed email "${badEmail}" to fail validation`,
      );
    }
  });

  it('4. trims and normalizes valid email addresses to lowercase', async () => {
    const user = new User({
      name: 'Alice Smith',
      email: '  Alice.Smith+DermaGuard@Sub.Example.CO.UK  ',
      password: 'ValidPassword123!',
    });

    await user.validate();
    assert.equal(user.email, 'alice.smith+dermaguard@sub.example.co.uk');
  });

  it('5. trims name and enforces sensible length and character constraints', async () => {
    const validUser = new User({
      name: '  Jane Doe  ',
      email: 'jane@example.com',
      password: 'ValidPassword123!',
    });
    await validUser.validate();
    assert.equal(validUser.name, 'Jane Doe');

    const tooShort = new User({
      name: ' A ',
      email: 'jane@example.com',
      password: 'ValidPassword123!',
    });
    await assert.rejects(
      () => tooShort.validate(),
      (err) => {
        assert.equal(err.name, 'ValidationError');
        assert.equal(err.errors.name.message, 'Name must be at least 2 characters long.');
        return true;
      },
    );

    const tooLong = new User({
      name: 'A'.repeat(USER_CONSTRAINTS.NAME_MAX_LENGTH + 1),
      email: 'jane@example.com',
      password: 'ValidPassword123!',
    });
    await assert.rejects(
      () => tooLong.validate(),
      (err) => {
        assert.equal(err.name, 'ValidationError');
        assert.ok(err.errors.name);
        return true;
      },
    );

    const controlCharName = new User({
      name: 'Jane\nDoe',
      email: 'jane@example.com',
      password: 'ValidPassword123!',
    });
    await assert.rejects(
      () => controlCharName.validate(),
      (err) => {
        assert.equal(err.name, 'ValidationError');
        assert.ok(err.errors.name);
        return true;
      },
    );
  });

  it('6. enforces password length limits without leaking raw passwords and hashes before save', async () => {
    const shortSecret = 'Short1!';
    const shortPasswordUser = new User({
      name: 'Alice Smith',
      email: 'alice@example.com',
      password: shortSecret,
    });
    await assert.rejects(
      () => shortPasswordUser.validate(),
      (err) => {
        assert.equal(err.name, 'ValidationError');
        assert.ok(err.errors.password);
        assert.equal(err.message.includes(shortSecret), false);
        assert.equal(err.errors.password.message.includes(shortSecret), false);
        return true;
      },
    );

    const tooLongSecret = 'P'.repeat(USER_CONSTRAINTS.PASSWORD_MAX_LENGTH + 1);
    const longPasswordUser = new User({
      name: 'Alice Smith',
      email: 'alice@example.com',
      password: tooLongSecret,
    });
    await assert.rejects(
      () => longPasswordUser.validate(),
      (err) => {
        assert.equal(err.name, 'ValidationError');
        assert.ok(err.errors.password);
        assert.equal(err.message.includes(tooLongSecret), false);
        return true;
      },
    );

    const multibyteOver72Bytes = new User({
      name: 'Alice Smith',
      email: 'alice@example.com',
      // 20 4-byte emojis = 20 UTF-16 code units (< 72 chars) but 80 UTF-8 bytes (> 72 bytes)
      password: '🔒'.repeat(20),
    });
    await assert.rejects(
      () => multibyteOver72Bytes.validate(),
      (err) => {
        assert.equal(err.name, 'ValidationError');
        assert.ok(err.errors.password);
        return true;
      },
    );

    const nullByteSecret = 'Pass\0word123!';
    const nullBytePasswordUser = new User({
      name: 'Alice Smith',
      email: 'alice@example.com',
      password: nullByteSecret,
    });
    await assert.rejects(
      () => nullBytePasswordUser.validate(),
      (err) => {
        assert.equal(err.name, 'ValidationError');
        assert.equal(err.errors.password.message, 'Password must not contain null bytes.');
        assert.equal(err.message.includes(nullByteSecret), false);
        return true;
      },
    );

    const plaintext = '  KeepLeadingSpacePass123!  ';
    let persistedDoc = null;

    await withStubbedUserCollection(
      {
        insertOne: async (doc) => {
          persistedDoc = doc;
          return { acknowledged: true, insertedId: doc._id };
        },
      },
      async () => {
        const user = new User({
          name: 'Alice Smith',
          email: 'alice@example.com',
          password: plaintext,
        });

        await user.save();

        assert.notEqual(user.password, plaintext);
        assert.ok(user.password.startsWith(`$2b$${BCRYPT_SALT_ROUNDS}$`) || user.password.startsWith(`$2a$${BCRYPT_SALT_ROUNDS}$`));
        assert.equal(bcrypt.getRounds(user.password), BCRYPT_SALT_ROUNDS);
        assert.equal(persistedDoc.password, user.password);
        assert.equal(await bcrypt.compare(plaintext, persistedDoc.password), true);
      },
    );
  });

  it('7. does not hash the password twice on an unrelated save and hashes when modified', async () => {
    const updatePayloads = [];
    const storedId = new mongoose.Types.ObjectId();
    const storedHash = await bcrypt.hash('StoredStrongPass123!', BCRYPT_SALT_ROUNDS);

    await withStubbedUserCollection(
      {
        insertOne: async (doc) => ({ acknowledged: true, insertedId: doc._id }),
        findOne: async (_filter, options) => {
          const base = {
            _id: storedId,
            name: 'Queried User',
            email: 'queried@example.com',
          };
          if (options?.projection?.password === 0) {
            return base;
          }
          return { ...base, password: storedHash };
        },
        updateOne: async (_where, update) => {
          updatePayloads.push(update);
          return { matchedCount: 1, modifiedCount: 1 };
        },
      },
      async () => {
        const plaintext = 'InitialStrongPass123!';
        const user = new User({
          name: 'Alice Smith',
          email: 'alice@example.com',
          password: plaintext,
        });

        await user.save();
        const firstHash = user.password;

        // Unrelated update (e.g., changing name) must not re-hash password
        user.name = 'Alice Johnson';
        await user.save();

        assert.equal(user.password, firstHash);
        assert.equal(await user.comparePassword(plaintext), true);
        assert.equal(updatePayloads.length, 1);
        assert.equal(updatePayloads[0].$set?.password, undefined);

        // Verify saving an existing document loaded via default query (password unselected)
        const queriedWithoutPassword = await User.findOne({ email: 'queried@example.com' });
        assert.equal(queriedWithoutPassword.isSelected('password'), false);
        queriedWithoutPassword.name = 'Queried User Updated';
        await queriedWithoutPassword.save();

        assert.equal(queriedWithoutPassword.password, undefined);
        assert.equal(updatePayloads.length, 2);
        assert.equal(updatePayloads[1].$set?.password, undefined);

        // Verify saving an existing document loaded WITH +password on an unrelated update preserves hash
        const queriedWithPassword = await User.findOne({ email: 'queried@example.com' }).select('+password');
        assert.equal(queriedWithPassword.password, storedHash);
        queriedWithPassword.name = 'Auth User Renamed';
        await queriedWithPassword.save();

        assert.equal(queriedWithPassword.password, storedHash);
        assert.equal(updatePayloads.length, 3);
        assert.equal(updatePayloads[2].$set?.password, undefined);

        // Verify modifying password on an existing document hashes the new password
        const updatedPlaintext = 'UpdatedStrongPass456!';
        queriedWithPassword.password = updatedPlaintext;
        await queriedWithPassword.save();

        assert.notEqual(queriedWithPassword.password, storedHash);
        assert.notEqual(queriedWithPassword.password, updatedPlaintext);
        assert.equal(updatePayloads.length, 4);
        assert.equal(updatePayloads[3].$set?.password, queriedWithPassword.password);
        assert.equal(await queriedWithPassword.comparePassword(updatedPlaintext), true);
      },
    );
  });

  it('8. returns true when comparePassword receives the correct candidate password', async () => {
    await withStubbedUserCollection(
      {
        insertOne: async (doc) => ({ acknowledged: true, insertedId: doc._id }),
      },
      async () => {
        const plaintext = 'CorrectHorseBatteryStaple1!';
        const user = new User({
          name: 'Alice Smith',
          email: 'alice@example.com',
          password: plaintext,
        });

        await user.save();

        const isMatch = await user.comparePassword(plaintext);
        assert.equal(isMatch, true);
      },
    );
  });

  it('9. returns false for incorrect or invalid candidate passwords and rejects if hash is unloaded', async () => {
    await withStubbedUserCollection(
      {
        insertOne: async (doc) => ({ acknowledged: true, insertedId: doc._id }),
      },
      async () => {
        const maxLengthPassword = 'A'.repeat(USER_CONSTRAINTS.PASSWORD_MAX_BYTES);
        const user = new User({
          name: 'Alice Smith',
          email: 'alice@example.com',
          password: maxLengthPassword,
        });

        await user.save();

        assert.equal(await user.comparePassword('WrongPassword123!'), false);
        assert.equal(await user.comparePassword(''), false);
        assert.equal(await user.comparePassword('Pass\0word123!'), false);
        assert.equal(await user.comparePassword(null), false);
        assert.equal(await user.comparePassword(undefined), false);
        assert.equal(await user.comparePassword(12345678), false);
        assert.equal(await user.comparePassword({ $ne: '' }), false);
        // Prevent bcrypt 72-byte truncation bypass where prefix matches stored 72-byte password
        assert.equal(await user.comparePassword(`${maxLengthPassword}extra`), false);

        // Exact 72-byte multi-byte UTF-8 boundary check (36 * 2-byte 'é' = 72 bytes)
        const exact72Utf8 = 'é'.repeat(36);
        const utf8User = new User({
          name: 'Utf8 Boundary',
          email: 'utf8@example.com',
          password: exact72Utf8,
        });
        await utf8User.save();
        assert.equal(await utf8User.comparePassword(exact72Utf8), true);
        assert.equal(await utf8User.comparePassword(`${exact72Utf8}a`), false);

        // Corrupted/non-bcrypt stored hash fails closed
        const corruptHashUser = User.hydrate({
          _id: new mongoose.Types.ObjectId(),
          name: 'Corrupt Hash',
          email: 'corrupt@example.com',
          password: 'not-a-valid-bcrypt-hash',
        });
        assert.equal(await corruptHashUser.comparePassword('AnyPassword123!'), false);

        const unloadedUser = new User({
          name: 'No Hash Loaded',
          email: 'nohash@example.com',
        });
        await assert.rejects(
          () => unloadedUser.comparePassword('AnyPassword123!'),
          /select "\+password"/,
        );
      },
    );
  });

  it('10. excludes password from ordinary query selection by default unless explicitly selected', async () => {
    const passwordPath = userSchema.path('password');
    assert.equal(passwordPath.options.select, false);
    assert.equal(passwordPath.selected, false);

    const recordedQueries = [];
    const storedRecord = {
      _id: new mongoose.Types.ObjectId(),
      name: 'Alice Smith',
      email: 'alice@example.com',
      password: '$2b$12$examplehashvalueexamplehashvalueexamplehashvalu',
    };

    await withStubbedUserCollection(
      {
        findOne: async (filter, options) => {
          recordedQueries.push({ op: 'findOne', filter, projection: options?.projection });
          if (options?.projection?.password === 0 || (options?.projection && !('password' in options.projection))) {
            const { password: _omitted, ...publicRecord } = storedRecord;
            return publicRecord;
          }
          return { ...storedRecord };
        },
        find: (filter, options) => {
          recordedQueries.push({ op: 'find', filter, projection: options?.projection });
          const { password: _omitted, ...publicRecord } = storedRecord;
          return {
            toArray: async () => [publicRecord],
          };
        },
      },
      async () => {
        const defaultUser = await User.findOne({ email: '  ALICE@Example.COM  ' });
        assert.equal(defaultUser.password, undefined);
        assert.deepEqual(recordedQueries[0].filter, { email: 'alice@example.com' });
        assert.deepEqual(recordedQueries[0].projection, { password: 0 });

        const byIdUser = await User.findById(storedRecord._id);
        assert.equal(byIdUser.password, undefined);
        assert.deepEqual(recordedQueries[1].projection, { password: 0 });

        const listUsers = await User.find({});
        assert.equal(listUsers[0].password, undefined);
        assert.deepEqual(recordedQueries[2].projection, { password: 0 });

        const leanUser = await User.findOne({ email: 'alice@example.com' }).lean();
        assert.equal(leanUser.password, undefined);
        assert.deepEqual(recordedQueries[3].projection, { password: 0 });

        const inclusionUser = await User.findOne({ email: 'alice@example.com' }).select('name email');
        assert.equal(inclusionUser.password, undefined);
        assert.deepEqual(recordedQueries[4].projection, { name: 1, email: 1 });

        const authUser = await User.findOne({ email: 'alice@example.com' }).select('+password');
        assert.equal(authUser.password, storedRecord.password);
        assert.equal(recordedQueries[5].projection, undefined);
      },
    );
  });

  it('11. defines a unique database index on normalized email without duplicate index definitions', () => {
    const indexes = userSchema.indexes();
    const emailIndexes = indexes.filter(([fields]) => fields.email === 1);

    assert.equal(emailIndexes.length, 1);
    assert.deepEqual(emailIndexes[0][0], { email: 1 });
    assert.equal(emailIndexes[0][1].unique, true);
  });

  it('12. does not expose password through normal document serialization or API/logger wrappers', async () => {
    await withStubbedUserCollection(
      {
        insertOne: async (doc) => ({ acknowledged: true, insertedId: doc._id }),
      },
      async () => {
        const plaintext = 'SuperSecretPass123!';
        const user = new User({
          name: 'Alice Smith',
          email: 'alice@example.com',
          password: plaintext,
        });

        await user.save();

        const hash = user.password;
        assert.ok(typeof hash === 'string' && hash.length > 0);

        const asJson = user.toJSON();
        const asObject = user.toObject();
        const stringified = JSON.stringify(user);
        const inspected = util.inspect(user);
        const apiEnvelope = JSON.stringify(
          new ApiResponse({
            statusCode: 201,
            message: 'User created',
            data: { user },
          }),
        );
        const redactedLog = JSON.stringify(redactSensitiveData({ user: asObject, password: plaintext }));

        assert.equal(Object.hasOwn(asJson, 'password'), false);
        assert.equal(Object.hasOwn(asObject, 'password'), false);
        assert.equal(stringified.includes('password'), false);
        assert.equal(stringified.includes(hash), false);
        assert.equal(stringified.includes(plaintext), false);
        assert.equal(inspected.includes(hash), false);
        assert.equal(inspected.includes(plaintext), false);
        assert.equal(apiEnvelope.includes(hash), false);
        assert.equal(apiEnvelope.includes(plaintext), false);
        assert.equal(redactedLog.includes(plaintext), false);
        assert.equal(redactedLog.includes(hash), false);
      },
    );
  });
});
