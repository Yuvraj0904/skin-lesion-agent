// Standalone drill. Only connect to fresh loopback ports assigned by Docker.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { it } from 'node:test';
import mongoose from 'mongoose';
import { Lesion } from '../src/models/lesion.model.js';
import { LesionRecord } from '../src/models/lesionRecord.model.js';
import { createImageStorageService } from '../src/services/imageStorage.service.js';
import { createLesionService } from '../src/services/lesion.service.js';

function docker(...args) {
  return execFileSync('docker', args, { encoding: 'utf8', timeout: 60000 }).trim();
}

it('restores synthetic lesion records and verifies owner-scoped image reads', async () => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'dg-recovery-'));
  const containers = [];
  const start = async () => {
    const id = docker('run', '-d', '--rm', '--tmpfs', '/data/db', '-p', '127.0.0.1::27017', 'mongo:7');
    assert.match(id, /^[a-f0-9]{64}$/);
    containers.push(id);
    const address = docker('port', id, '27017/tcp');
    assert.match(address, /^127\.0\.0\.1:\d+$/);
    await mongoose.connect('mongodb://' + address + '/recovery_fixture?directConnection=true',
      { autoIndex: false, autoCreate: false });
    return id;
  };
  try {
    const source = await start();
    const original = path.join(root, 'original');
    const storage = createImageStorageService({ baseDir: original });
    const owners = [new mongoose.Types.ObjectId(), new mongoose.Types.ObjectId()].map(String);
    const bytes = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=', 'base64');
    const file = { buffer: bytes, originalname: 'fixture.png', mimetype: 'image/png' };
    const lesionId = 'les_fixture';
    const recordId = 'rec_fixture';
    const uploadTimestamp = new Date();
    const imageReference = await storage.saveOriginalImage({ userId: owners[0], lesionId, recordId, file });
    const lesion = await Lesion.create({ userId: owners[0], lesionId, name: 'Fixture',
      uploadTimestamp, recordCount: 1, originalImageReference: imageReference });
    const record = await LesionRecord.create({ userId: owners[0], lesionId, recordId,
      lesionRef: lesion._id, imageReference, uploadTimestamp, isOriginal: true });
    await Lesion.createIndexes();
    await LesionRecord.createIndexes();
    const snapshot = async () => Promise.all([Lesion, LesionRecord].map(async model => ({
      rows: await model.find().lean(),
      indexes: (await model.collection.indexes()).sort((a, b) => a.name.localeCompare(b.name)),
    })));
    const before = await snapshot();
    await mongoose.disconnect();
    const archive = path.join(root, 'backup.gz');
    docker('exec', source, 'mongodump', '--db=recovery_fixture', '--gzip', '--archive=/tmp/backup.gz');
    docker('cp', source + ':/tmp/backup.gz', archive);
    const files = path.join(root, 'files');
    await fs.cp(original, files, { recursive: true });
    const target = await start();
    assert.notEqual(target, source);
    assert.equal((await mongoose.connection.db.listCollections().toArray()).length, 0);
    docker('cp', archive, target + ':/tmp/backup.gz');
    docker('exec', target, 'mongorestore', '--gzip', '--archive=/tmp/backup.gz', '--stopOnError');
    const restored = path.join(root, 'restored');
    await fs.cp(files, restored, { recursive: true });
    assert.deepEqual(await snapshot(), before);
    assert.equal(String(record.lesionRef), String(lesion._id));
    const service = createLesionService({ storageLocalDir: restored }, { agentClient: {} });
    const read = userId => service.getRecordImage({ userId, lesionId, recordId });
    assert.deepEqual((await read(owners[0])).buffer, bytes);
    await assert.rejects(read(owners[1]), { statusCode: 404, code: 'RECORD_NOT_FOUND' });
    await fs.writeFile(path.join(restored, imageReference.storageKey), Buffer.from('corrupt'));
    await assert.rejects(read(owners[0]), /integrity verification/);
    console.log('Restored 1 lesion, 1 record, 1 PNG and matching indexes. Owner read, denial and digest checks passed.');
  } finally {
    await mongoose.disconnect();
    for (const id of containers) docker('stop', id);
    await fs.rm(root, { recursive: true, force: true });
  }
});
