import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { AppProvider } from '../src/context/AppContext.jsx';
import { AgentAnalysisResultView } from '../src/features/lesions/components/AgentAnalysisResultView.jsx';
import { LesionDetailPage } from '../src/pages/LesionDetailPage.jsx';
import { createApiClient } from '../src/services/apiClient.js';

describe('Phase 6 — PDF Report Download UI', () => {
  const originalCreateObjectURL = URL.createObjectURL;
  const originalRevokeObjectURL = URL.revokeObjectURL;

  beforeEach(() => {
    URL.createObjectURL = vi.fn(() => 'blob:mock-pdf-url');
    URL.revokeObjectURL = vi.fn();
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
  });

  afterEach(() => {
    URL.createObjectURL = originalCreateObjectURL;
    URL.revokeObjectURL = originalRevokeObjectURL;
    vi.restoreAllMocks();
  });

  it('preserves the safety rejection code for PDF blobs while masking server failures', async () => {
    const client = createApiClient('http://localhost');
    const body = new Blob(['{}']);
    body.text = async () => JSON.stringify({ error: { code: 'REPORT_SAFETY_REJECTED', message: 'test detail' } });
    const request = status => client.post('/test', {}, {
      adapter: async () => { throw { response: { status, data: body } }; },
    });
    await expect(request(422)).rejects.toMatchObject({ code: 'REPORT_SAFETY_REJECTED', statusCode: 422 });
    await expect(request(500)).rejects.toMatchObject({ message: expect.not.stringContaining('test detail') });
  });

  const baseAnalysis = {
    lesionId: 'les_pdf_1',
    previousRecordId: 'rec_1',
    currentRecordId: 'rec_2',
    completionStatus: 'completed_with_warnings',
    imageQuality: { overall_status: 'fair' },
    safetyValidation: { passed: true, rejected_claims: [] },
    warnings: ['Uneven illumination'],
    missingInformation: [],
    toolsExecuted: ['image_quality_tool', 'report_generation_tool'],
    finalReport: {
      educational_summary: '### Summary\nEducational note.',
      recommended_next_step: 'Consult a dermatologist.',
      limitations: ['Experimental only.'],
      unavailable_or_failed_items: [],
    },
    disclaimer: 'DermaGuard AI is NOT a medical device.',
  };

  it('renders Download PDF button, loading state, success notice, and error alert', () => {
    const onDownloadPdf = vi.fn();
    const { rerender } = render(
      <AgentAnalysisResultView
        analysis={baseAnalysis}
        onDownloadPdf={onDownloadPdf}
        isDownloadingPdf={false}
      />,
    );

    const btn = screen.getByRole('button', { name: 'Download PDF' });
    expect(btn).toBeEnabled();
    fireEvent.click(btn);
    expect(onDownloadPdf).toHaveBeenCalledTimes(1);

    rerender(
      <AgentAnalysisResultView
        analysis={baseAnalysis}
        onDownloadPdf={onDownloadPdf}
        isDownloadingPdf={true}
        pdfError=""
      />,
    );
    const loadingBtn = screen.getByRole('button', { name: 'Generating PDF...' });
    expect(loadingBtn).toBeDisabled();
    expect(loadingBtn).toHaveAttribute('aria-busy', 'true');

    rerender(
      <AgentAnalysisResultView
        analysis={baseAnalysis}
        onDownloadPdf={onDownloadPdf}
        isDownloadingPdf={false}
        pdfSuccess="PDF report downloaded (report.pdf)."
      />,
    );
    expect(screen.getByRole('status')).toHaveTextContent('PDF report downloaded (report.pdf).');

    rerender(
      <AgentAnalysisResultView
        analysis={baseAnalysis}
        onDownloadPdf={onDownloadPdf}
        isDownloadingPdf={false}
        pdfError="PDF report generation failed."
      />,
    );
    expect(screen.getByRole('alert')).toHaveTextContent('PDF report generation failed.');
  });

  it('handles full download flow and prevents duplicate clicks while in flight', async () => {
    let resolvePdf;
    const downloadReportPdf = vi.fn(
      () =>
        new Promise((resolve) => {
          resolvePdf = resolve;
        }),
    );

    const mockAuthApi = {
      getCurrentUser: vi.fn().mockResolvedValue({
        id: 'u1',
        name: 'QA User',
        email: 'qa@example.test',
      }),
      login: vi.fn(),
      register: vi.fn(),
      logout: vi.fn(),
    };

    const mockLesionsApi = {
      getLesionDetails: vi.fn().mockResolvedValue({
        lesion: { lesionId: 'les_pdf_1', name: 'QA Spot', description: '', recordCount: 2 },
        records: [
          {
            recordId: 'rec_1',
            uploadTimestamp: '2026-12-20T10:00:00Z',
            imageUrl: '/api/lesions/les_pdf_1/records/rec_1/image',
            isOriginal: true,
            imageQuality: { overall_status: 'fair' },
          },
          {
            recordId: 'rec_2',
            uploadTimestamp: '2026-12-26T10:00:00Z',
            imageUrl: '/api/lesions/les_pdf_1/records/rec_2/image',
            isOriginal: false,
            imageQuality: { overall_status: 'fair' },
          },
        ],
        comparisons: [],
      }),
      requestAgentAnalysis: vi.fn().mockResolvedValue({
        ...baseAnalysis, lesionComparison: { status: 'available', comparison_id: 'ephemeral_agent_id' },
      }),
      downloadReportPdf,
    };

    render(
      <AppProvider authApi={mockAuthApi} lesionsApi={mockLesionsApi}>
        <MemoryRouter initialEntries={['/lesions/les_pdf_1']}>
          <Routes>
            <Route path="/lesions/:lesionId" element={<LesionDetailPage />} />
          </Routes>
        </MemoryRouter>
      </AppProvider>,
    );

    await waitFor(() => expect(screen.getByText('QA Spot')).toBeInTheDocument());

    const prevButtons = screen.getAllByRole('button', { name: 'Select as Previous' });
    const currButtons = screen.getAllByRole('button', { name: 'Select as Current' });
    fireEvent.click(prevButtons[0]);
    fireEvent.click(currButtons[1]);

    fireEvent.click(screen.getByRole('button', { name: /Run Guided Analysis/i }));
    fireEvent.click(screen.getByRole('checkbox'));
    fireEvent.click(screen.getByRole('button', { name: /Confirm & Run Guided Analysis/i }));

    await waitFor(() => expect(screen.getByRole('button', { name: 'Download PDF' })).toBeInTheDocument());

    const downloadBtn = screen.getByRole('button', { name: 'Download PDF' });
    fireEvent.click(downloadBtn);
    fireEvent.click(downloadBtn);

    expect(downloadReportPdf).toHaveBeenCalledTimes(1);
    const [lesion, current, payload] = downloadReportPdf.mock.calls[0];
    expect([lesion, current, payload.previousRecordId]).toEqual(['les_pdf_1', 'rec_2', 'rec_1']);
    expect(payload).not.toHaveProperty('comparisonId');
    expect(screen.getByRole('button', { name: 'Generating PDF...' })).toBeDisabled();

    resolvePdf({
      blob: new Blob(['%PDF-1.4'], { type: 'application/pdf' }),
      filename: 'dermaguard-report-les_pdf_1-rec_2.pdf',
    });

    await waitFor(() =>
      expect(
        screen.getByText('PDF report downloaded (dermaguard-report-les_pdf_1-rec_2.pdf).'),
      ).toBeInTheDocument(),
    );
    expect(URL.createObjectURL).toHaveBeenCalledTimes(1);
    downloadReportPdf.mockRejectedValueOnce(Object.assign(new Error(), { code: 'REPORT_SAFETY_REJECTED' }));
    fireEvent.click(screen.getByRole('button', { name: 'Download PDF' }));
    const fallback = await screen.findByRole('button', { name: 'Download record-only PDF' });
    expect(downloadReportPdf).toHaveBeenCalledTimes(2);
    fireEvent.click(fallback);
    const summary = downloadReportPdf.mock.calls[2][2];
    expect(summary.previousRecordId).toBe('rec_1');
    expect(summary.educationalExplanation).toBe('');
    expect(summary.warnings).toEqual([]);
    expect(summary.limitations).toEqual([]);
  });
});
