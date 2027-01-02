import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { LesionTimeline } from '../src/features/lesions/components/LesionTimeline.jsx';

const data = { version: 'model-1', artifact_sha256: 'a'.repeat(64),
  predictedAt: '2026-01-20T00:00:00Z', heatmap: 'iVBORw0KGgo=',
  raw: { ACK: .5, BCC: .1, NEV: .1, SCC: .1, SEK: .1, MEL: .1 }, calibrated: null };
const photo = { lesionId: 'les_1', recordId: 'rec_1', image: { imageUrl: '/api/test.png' },
  uploadTimestamp: '2026-01-19T00:00:00Z' };

it('retains saved results and adjusts the attribution overlay when offline', async () => {
  const api = { modelStatus: vi.fn().mockResolvedValue({ available: false }) };
  const onPdf = vi.fn();
  render(<LesionTimeline records={[{ ...photo, mlPredictions: [data] }]} api={api} onPdf={onPdf} />);
  expect(await screen.findByText(/Research model unavailable/)).toBeInTheDocument();
  expect(screen.queryByText('Run assessment')).toBeNull();
  expect(screen.getByText('50.0%')).toBeInTheDocument();
  expect(screen.getByText(/Raw, uncalibrated scores/)).toBeInTheDocument();
  fireEvent.change(screen.getByRole('slider'), { target: { value: '25' } });
  expect(screen.getByAltText('Model attention map')).toHaveStyle({ opacity: '0.25' });
  fireEvent.click(screen.getByText('Download report'));
  expect(onPdf).toHaveBeenCalledWith('rec_1');
});

it('only compares scores from matching model artifacts and offers historical versions', () => {
  const newer = { ...data, version: 'model-2', artifact_sha256: 'b'.repeat(64) };
  const records = [{ ...photo, mlPredictions: [data] },
    { ...photo, recordId: 'rec_2', mlPredictions: [data, newer] }];
  render(<LesionTimeline records={records} />);
  expect(screen.queryByText(/Previous photograph shown/)).toBeNull();
  fireEvent.change(screen.getAllByLabelText('Saved model version')[1],
    { target: { value: data.artifact_sha256 } });
  expect(screen.getByText(/Previous photograph shown/)).toBeInTheDocument();
  expect(screen.queryByText('Download report')).toBeNull();
});

it('requests only the selected server record and displays errors without scores', async () => {
  const api = { modelStatus: vi.fn().mockResolvedValue({ available: true, version: 'model-1' }),
    predictRecord: vi.fn().mockRejectedValueOnce(new Error()).mockResolvedValueOnce(data) };
  const save = vi.fn();
  render(<LesionTimeline records={[photo]} api={api} onSave={save} />);
  fireEvent.click(await screen.findByText('Run assessment'));
  expect(await screen.findByRole('alert')).toBeInTheDocument();
  expect(screen.queryByText('MEL')).toBeNull();
  fireEvent.click(screen.getByText('Run assessment'));
  await waitFor(() => expect(save).toHaveBeenCalledWith('rec_1', data));
  expect(api.predictRecord).toHaveBeenCalledWith('les_1', 'rec_1', expect.any(AbortSignal));
});

it('keeps mismatched versions separate even when the digest matches', () => {
  render(<LesionTimeline records={[{ ...photo, mlPredictions: [{ ...data, version: 'other' }] },
    { ...photo, recordId: 'rec_2', mlPredictions: [data] }]} />);
  expect(screen.getByText(/No matching model version/)).toBeInTheDocument();
  expect(screen.queryByText(/Previous photograph shown/)).toBeNull();
});

it('compares like score bases and recovers from a failed status request', async () => {
  const modelStatus = vi.fn().mockRejectedValueOnce(new Error('internal'))
    .mockResolvedValueOnce({ available: false });
  render(<LesionTimeline api={{ modelStatus }} records={[{ ...photo, mlPredictions: [data] },
    { ...photo, recordId: 'rec_2', mlPredictions: [{ ...data, calibrated: data.raw }] }]} />);
  expect(await screen.findByText(/Could not check/)).toBeInTheDocument();
  fireEvent.click(screen.getByText('Refresh model status'));
  expect(await screen.findByText(/Research model unavailable/)).toBeInTheDocument();
  expect(screen.getByText(/No previous calibrated scores/)).toBeInTheDocument();
  fireEvent.click(screen.getByLabelText('Show raw scores'));
  expect(screen.getByText(/Previous photograph shown/)).toBeInTheDocument();
});

it('withholds class attribution when the highest scores tie', () => {
  const tied = { ...data, raw: { ...data.raw, ACK: .3, BCC: .3 } };
  render(<LesionTimeline records={[{ ...photo, mlPredictions: [tied] }]} />);
  expect(screen.getByText(/highest scores are tied/)).toBeInTheDocument();
  expect(screen.queryByRole('slider')).toBeNull();
});

it('withholds scores and attention maps when an assessment abstains', () => {
  render(<LesionTimeline records={[{ ...photo, abstained: true, mlPredictions: [data] }]} />);
  expect(screen.getByText(/could not assess this photograph/)).toBeInTheDocument();
  expect(screen.queryByText('50.0%')).toBeNull();
  expect(screen.queryByAltText('Model attention map')).toBeNull();
});

it('explains a temporary request limit without showing a result', async () => {
  const api = {
    modelStatus: vi.fn().mockResolvedValue({ available: true }),
    predictRecord: vi.fn().mockRejectedValue({ statusCode: 429 }),
  };
  render(<LesionTimeline records={[photo]} api={api} />);
  fireEvent.click(await screen.findByText('Run assessment'));
  expect(await screen.findByRole('alert')).toHaveTextContent(/too many requests/i);
  expect(screen.queryByText('Model attention map')).toBeNull();
});
