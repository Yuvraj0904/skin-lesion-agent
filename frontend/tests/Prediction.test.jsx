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
  expect(screen.queryByText('Run model')).toBeNull();
  expect(screen.getByText('50.00%')).toBeInTheDocument();
  fireEvent.change(screen.getByRole('slider'), { target: { value: '25' } });
  expect(screen.getByAltText('Grad-CAM attribution')).toHaveStyle({ opacity: '0.25' });
  fireEvent.click(screen.getByText('Download latest scores PDF'));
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
  expect(screen.getAllByText('Download latest scores PDF')).toHaveLength(1);
});

it('requests only the selected server record and displays errors without scores', async () => {
  const api = { modelStatus: vi.fn().mockResolvedValue({ available: true, version: 'model-1' }),
    predictRecord: vi.fn().mockRejectedValueOnce(new Error()).mockResolvedValueOnce(data) };
  const save = vi.fn();
  render(<LesionTimeline records={[photo]} api={api} onSave={save} />);
  fireEvent.click(await screen.findByText('Run model'));
  expect(await screen.findByRole('alert')).toBeInTheDocument();
  expect(screen.queryByText('MEL')).toBeNull();
  fireEvent.click(screen.getByText('Run model'));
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
