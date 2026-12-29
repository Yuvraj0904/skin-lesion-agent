import { ApiError } from '../utils/ApiError.js';

export const classes = ['ACK', 'BCC', 'MEL', 'NEV', 'SCC', 'SEK'];
const digest = /^[a-f0-9]{64}$/;
const version = /^[A-Za-z0-9._-]{1,64}$/;
const validIdentity = (p) => typeof p?.version === 'string' && version.test(p.version)
  && typeof p.artifact_sha256 === 'string' && digest.test(p.artifact_sha256);

function scores(values) {
  return values && Object.keys(values).length === classes.length &&
    classes.every(k => Number.isFinite(values[k]) && values[k] >= 0 && values[k] <= 1) &&
    Math.abs(classes.reduce((sum, k) => sum + values[k], 0) - 1) <= 1e-6;
}

// Only pass through the two messages the score graph can render. Never expose
// stored free-form prose, even when reading a record from an older release.
function groundedExplanation(p) {
  if (!p.explanation) return null;
  const values = p.calibrated ?? p.raw;
  const [first, second] = [...classes].sort((a, b) => values[b] - values[a]);
  if (values[first] === values[second]) return null;
  const label = key => `${key} (${(100 * values[key]).toFixed(2)}%)`;
  const lead = `The highest ${p.calibrated ? 'calibrated' : 'raw'} model score is ${label(first)}.`;
  const suffix = ' These scores do not establish a diagnosis.';
  const pair = `${lead} The next score is ${label(second)}.`;
  return [lead + suffix, pair + suffix].includes(p.explanation) ? p.explanation : null;
}

function valid(p, sha) {
  return validIdentity(p) && digest.test(sha) && p.image_sha256 === sha &&
    scores(p.raw) && (p.calibrated === null || scores(p.calibrated)) &&
    (p.heatmap === null || (typeof p.heatmap === 'string' && p.heatmap.length <= 300000 &&
      /^iVBORw0KGgo[A-Za-z0-9+/]+=*$/.test(p.heatmap))) &&
    (p.explanation === null || (typeof p.explanation === 'string' && p.explanation.length <= 400));
}

export function savedPredictions(record) {
  return (record.mlPredictions ?? []).filter(p => valid(p, record.imageReference?.sha256))
    .map(p => ({ ...p, explanation: groundedExplanation(p) }));
}

export function pdfPrediction(record) {
  const latest = savedPredictions(record).at(-1);
  if (!latest) return null;
  const { version, artifact_sha256, image_sha256, raw, calibrated } = latest;
  return { version, artifact_sha256, image_sha256, raw, calibrated };
}

function unavailable(code = 'MODEL_UNAVAILABLE') {
  return new ApiError({ statusCode: 503, code, message: 'Verified model results are unavailable.' });
}

export async function modelStatus(agent, userId) {
  const status = await agent.modelStatus({ userId });
  if (status?.available === false) return { available: false, version: null, artifact_sha256: null };
  if (status?.available !== true || !validIdentity(status)) throw unavailable('INVALID_MODEL_STATUS');
  return { available: true, version: status.version, artifact_sha256: status.artifact_sha256 };
}

export async function predictRecord({ Model, agent, filter, buffer, mimeType, sha }) {
  const status = await modelStatus(agent, filter.userId);
  if (!status.available) throw unavailable();
  const match = { ...filter, 'imageReference.sha256': sha };
  const cached = async () => {
    const record = await Model.findOne(match).lean();
    if (!record) throw unavailable('RECORD_CHANGED');
    return savedPredictions(record).find(p =>
      p.artifact_sha256 === status.artifact_sha256 && p.version === status.version);
  };
  const prior = await cached();
  if (prior) return prior;
  const result = await agent.predictImage({ userId: filter.userId, buffer, mimeType });
  if (!valid(result, sha) || result.version !== status.version ||
      result.artifact_sha256 !== status.artifact_sha256) throw unavailable('INVALID_MODEL_RESULT');
  const { version, artifact_sha256, image_sha256, raw, calibrated, heatmap } = result;
  const explanation = groundedExplanation(result);
  const prediction = { version, artifact_sha256, image_sha256, raw, calibrated, heatmap, explanation,
    predictedAt: new Date() };
  // Single-document conditional append preserves earlier versions and handles concurrent retries.
  const updated = await Model.findOneAndUpdate(
    { ...match, 'mlPredictions.artifact_sha256': { $ne: artifact_sha256 } },
    { $push: { mlPredictions: prediction } }, { returnDocument: 'after', runValidators: true },
  );
  if (updated) return prediction;
  const winner = await cached();
  if (!winner) throw unavailable('RECORD_CHANGED');
  return winner;
}
