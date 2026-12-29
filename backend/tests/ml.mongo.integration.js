// Standalone Docker integration check. Never connects to the application database.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { it } from 'node:test';
import mongoose from 'mongoose';
import { LesionRecord } from '../src/models/lesionRecord.model.js';
import { predictRecord, savedPredictions } from '../src/services/prediction.js';

function docker(...args) {
  return execFileSync('docker', args, { encoding: 'utf8', timeout: 60000 }).trim();
}

it('MongoDB preserves concurrent and versioned predictions in an ephemeral database', async () => {
  const id = docker('run', '-d', '--rm', '--tmpfs', '/data/db', '-p', '127.0.0.1::27017', 'mongo:7');
  assert.match(id, /^[a-f0-9]{64}$/);
  try {
    const address = docker('port', id, '27017/tcp');
    assert.match(address, /^127\.0\.0\.1:\d+$/);
    await mongoose.connect('mongodb://' + address + '/ml_fixture?directConnection=true');
    const filter = { userId: new mongoose.Types.ObjectId(), lesionId: 'les_fixture', recordId: 'rec_fixture' };
    const sha = 'a'.repeat(64);
    await LesionRecord.create({ ...filter, lesionRef: new mongoose.Types.ObjectId(),
      imageReference: { sha256: sha, storageKey: 'fixture', fileSizeBytes: 1, mimeType: 'image/png' } });
    const identity = { version: 'fixture1', artifact_sha256: 'b'.repeat(64) };
    const agent = {
      modelStatus: async () => ({ ...identity, available: true }),
      predictImage: async () => ({ ...identity, image_sha256: sha, calibrated: null, explanation: null,
        raw: { ACK: .5, BCC: .1, MEL: .1, NEV: .1, SCC: .1, SEK: .1 }, heatmap: null }),
    };
    const predict = () => predictRecord({ Model: LesionRecord, agent, filter, sha });
    await Promise.all([predict(), predict(), predict()]);
    identity.version = 'fixture2';
    identity.artifact_sha256 = 'c'.repeat(64);
    await predict();
    const record = await LesionRecord.findOne(filter).lean();
    assert.equal(record.mlPredictions.length, 2);
    assert.deepEqual(savedPredictions(record).map(p => p.version), ['fixture1', 'fixture2']);
  } finally {
    await mongoose.disconnect();
    docker('stop', id);
  }
});
