import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { describe, expect, it, vi } from 'vitest';
import { ROUTES, buildLesionDetailRoute } from '../src/constants/routes.js';
import { AppProvider } from '../src/context/AppContext.jsx';
import { AppRoutes } from '../src/routes/AppRouter.jsx';

function makeAuthApi() {
  return {
    getCurrentUser: vi.fn().mockResolvedValue({
      id: '507f1f77bcf86cd799439011',
      name: 'Alice Tracker',
      email: 'alice@example.com',
      createdAt: '2026-01-01T00:00:00.000Z',
      updatedAt: '2026-01-01T00:00:00.000Z',
    }),
    login: vi.fn(),
    register: vi.fn(),
    logout: vi.fn().mockResolvedValue({ success: true, data: null }),
  };
}

const SAMPLE_LESION = {
  lesionId: 'les_abc123',
  name: 'Left Forearm Spot',
  description: 'Near wrist crease',
  uploadTimestamp: '2026-02-01T10:00:00.000Z',
  latestUploadTimestamp: '2026-02-15T10:00:00.000Z',
  recordCount: 2,
  comparisonCount: 0,
  imageQuality: { overall_status: 'acceptable' },
};

const SAMPLE_RECORDS = [
  {
    recordId: 'rec_001',
    lesionId: 'les_abc123',
    uploadTimestamp: '2026-02-01T10:00:00.000Z',
    notes: 'Baseline photo',
    isOriginal: true,
    image: {
      imageUrl: '/api/lesions/les_abc123/records/rec_001/image',
      imageAvailable: true,
      width: 320,
      height: 320,
    },
    imageQuality: { overall_status: 'acceptable' },
    analysisResults: { overall_reliability: 'reliable' },
  },
  {
    recordId: 'rec_002',
    lesionId: 'les_abc123',
    uploadTimestamp: '2026-02-15T10:00:00.000Z',
    notes: 'Follow-up photo',
    isOriginal: false,
    image: {
      imageUrl: '/api/lesions/les_abc123/records/rec_002/image',
      imageAvailable: true,
      width: 320,
      height: 320,
    },
    imageQuality: { overall_status: 'fair' },
    analysisResults: { overall_reliability: 'reliable' },
  },
];

const UNRELIABLE_COMPARISON = {
  comparisonId: 'cmp_unrel1',
  lesionId: 'les_abc123',
  previousRecordId: 'rec_001',
  currentRecordId: 'rec_002',
  comparisonTimestamp: '2026-02-16T10:00:00.000Z',
  userConfirmedSameLesion: true,
  reliability: 'unreliable',
  reliabilityReasons: ['Image alignment failed due to insufficient matching features.'],
  previousImageQuality: { overall_status: 'acceptable' },
  currentImageQuality: { overall_status: 'poor' },
  alignment: { status: 'failed', is_reliable: false },
  detectedDifferences: {
    color_difference: { status: 'not_assessable', global_luminance_delta_l: 14.2 },
    shape_boundary_difference: { status: 'not_assessable' },
  },
  unavailableMeasurements: ['Spatial pixel-wise color difference map (normalized Lab dE)'],
  warnings: ['Poor image quality prevents reliable comparison.'],
  limitations: ['Photographic differences do NOT confirm biological change.'],
  disclaimer: 'Educational use only — NOT a medical diagnosis.',
  artifacts: {
    previous: '/api/lesions/les_abc123/comparisons/cmp_unrel1/artifacts/previous',
    current: '/api/lesions/les_abc123/comparisons/cmp_unrel1/artifacts/current',
    overlay: null,
    difference: null,
  },
};

function renderApp(lesionsApi, initialEntries = [ROUTES.LESIONS]) {
  return render(
    <AppProvider authApi={makeAuthApi()} lesionsApi={lesionsApi}>
      <MemoryRouter initialEntries={initialEntries}>
        <AppRoutes />
      </MemoryRouter>
    </AppProvider>,
  );
}

describe('Phase 5 — Frontend Lesion History & Comparison', () => {
  it('shows loading state and then empty state when user has no lesion records', async () => {
    let resolveList;
    const lesionsApi = {
      listLesions: vi.fn(
        () =>
          new Promise((resolve) => {
            resolveList = resolve;
          }),
      ),
    };

    renderApp(lesionsApi);
    await waitFor(() => {
      expect(screen.getByText(/Loading lesion records/i)).toBeInTheDocument();
      expect(lesionsApi.listLesions).toHaveBeenCalledTimes(1);
    });

    resolveList([]);
    await waitFor(() => {
      expect(screen.getByText(/No Lesion Records Yet/i)).toBeInTheDocument();
    });
  });

  it('displays API error state with retry button on lesion history load failure', async () => {
    const lesionsApi = {
      listLesions: vi
        .fn()
        .mockRejectedValueOnce(new Error('Network outage'))
        .mockResolvedValueOnce([SAMPLE_LESION]),
    };

    renderApp(lesionsApi);
    await waitFor(() => {
      expect(screen.getByRole('alert')).toHaveTextContent(/Network outage/i);
    });

    fireEvent.click(screen.getByRole('button', { name: /Retry/i }));
    await waitFor(() => {
      expect(screen.getByText('Left Forearm Spot')).toBeInTheDocument();
    });
  });

  it('renders populated lesion list and navigates to individual lesion timeline', async () => {
    const lesionsApi = {
      listLesions: vi.fn().mockResolvedValue([SAMPLE_LESION]),
      getLesionDetails: vi.fn().mockResolvedValue({
        lesion: SAMPLE_LESION,
        records: SAMPLE_RECORDS,
        comparisons: [],
      }),
    };

    renderApp(lesionsApi);
    await waitFor(() => {
      expect(screen.getByText('Left Forearm Spot')).toBeInTheDocument();
      expect(screen.getByText('les_abc123')).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole('link', { name: /Open Lesion/i }));
    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /Left Forearm Spot/i })).toBeInTheDocument();
      expect(screen.getByText('Baseline photo')).toBeInTheDocument();
      expect(screen.getByText('Follow-up photo')).toBeInTheDocument();
    });
  });

  it('requires explicit confirmation before comparison and displays unreliable comparison warnings', async () => {
    const lesionsApi = {
      getLesionDetails: vi.fn().mockResolvedValue({
        lesion: SAMPLE_LESION,
        records: SAMPLE_RECORDS,
        comparisons: [],
      }),
      requestComparison: vi.fn().mockResolvedValue(UNRELIABLE_COMPARISON),
    };

    renderApp(lesionsApi, [buildLesionDetailRoute('les_abc123')]);

    await waitFor(() => {
      expect(screen.getByText('Baseline photo')).toBeInTheDocument();
    });

    const selectPrevButtons = screen.getAllByRole('button', { name: /Select as Previous/i });
    const selectCurrButtons = screen.getAllByRole('button', { name: /Select as Current/i });

    fireEvent.click(selectPrevButtons[0]);
    fireEvent.click(selectCurrButtons[1]);

    const openCompareBtn = screen.getByRole('button', { name: /Review & Compare Selected/i });
    expect(openCompareBtn).toBeEnabled();
    openCompareBtn.focus();
    fireEvent.click(openCompareBtn);
    expect(screen.getByRole('dialog')).toHaveFocus();
    fireEvent.keyDown(window, { key: 'Tab', shiftKey: true });
    expect(screen.getByRole('button', { name: 'Cancel' })).toHaveFocus();
    fireEvent.keyDown(window, { key: 'Tab' });
    expect(screen.getByRole('button', { name: 'Close' })).toHaveFocus();
    fireEvent.keyDown(window, { key: 'Escape' });
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(openCompareBtn).toHaveFocus();
    fireEvent.click(openCompareBtn);

    // Explicit confirmation dialog appears with submit button disabled until checkbox is checked
    const dialog = screen.getByRole('dialog');
    expect(dialog).toBeInTheDocument();
    const confirmBtn = screen.getByRole('button', { name: /Confirm & Compare Images/i });
    expect(confirmBtn).toBeDisabled();
    expect(lesionsApi.requestComparison).not.toHaveBeenCalled();

    const checkbox = screen.getByRole('checkbox');
    fireEvent.click(checkbox);
    expect(confirmBtn).toBeEnabled();

    fireEvent.click(confirmBtn);

    await waitFor(() => {
      expect(lesionsApi.requestComparison).toHaveBeenCalledWith(
        'les_abc123',
        {
          previousRecordId: 'rec_001',
          currentRecordId: 'rec_002',
          confirmSameLesion: true,
        },
        expect.objectContaining({ signal: expect.any(AbortSignal) }),
      );
      expect(
        screen.getByText(/Comparison Unreliable — Not Suitable for Meaningful Visual Review/i),
      ).toBeInTheDocument();
      expect(screen.getByText(/Educational use only — NOT a medical diagnosis/i)).toBeInTheDocument();
    });
  });

  it('H5: resets comparison/selection state on lesion route change and ignores stale async responses', async () => {
    let resolveLesionA;
    const lesionA = { ...SAMPLE_LESION, lesionId: 'les_A', name: 'Lesion Alpha' };
    const lesionB = { ...SAMPLE_LESION, lesionId: 'les_B', name: 'Lesion Beta', comparisonCount: 0 };
    const cmpA = { ...UNRELIABLE_COMPARISON, comparisonId: 'cmp_alpha_only', lesionId: 'les_A' };

    const lesionsApi = {
      listLesions: vi.fn().mockResolvedValue([lesionA, lesionB]),
      getLesionDetails: vi.fn((id) => {
        if (id === 'les_A') {
          return new Promise((resolve) => {
            resolveLesionA = () =>
              resolve({ lesion: lesionA, records: SAMPLE_RECORDS, comparisons: [cmpA] });
          });
        }
        return Promise.resolve({ lesion: lesionB, records: SAMPLE_RECORDS, comparisons: [] });
      }),
    };

    const { Link, Route, Routes } = await import('react-router-dom');
    const { LesionDetailPage } = await import('../src/pages/LesionDetailPage.jsx');

    function NavWrapper() {
      return (
        <div>
          <Link to="/lesions/les_B">Go to Lesion B</Link>
          <Routes>
            <Route path="/lesions/:lesionId" element={<LesionDetailPage />} />
          </Routes>
        </div>
      );
    }

    render(
      <AppProvider authApi={makeAuthApi()} lesionsApi={lesionsApi}>
        <MemoryRouter initialEntries={['/lesions/les_A']}>
          <NavWrapper />
        </MemoryRouter>
      </AppProvider>,
    );

    // Wait for Lesion A request to be in flight, then switch to Lesion B BEFORE A resolves
    await waitFor(() =>
      expect(lesionsApi.getLesionDetails).toHaveBeenCalledWith(
        'les_A',
        expect.objectContaining({ signal: expect.any(AbortSignal) }),
      ),
    );
    fireEvent.click(screen.getByRole('link', { name: /Go to Lesion B/i }));

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /Lesion Beta/i })).toBeInTheDocument();
    });

    // Now resolve the STALE pending request for Lesion A; Lesion B MUST stay visible!
    resolveLesionA();
    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /Lesion Beta/i })).toBeInTheDocument();
      expect(screen.queryByText(/cmp_alpha_only/i)).not.toBeInTheDocument();
    });
  });

  it('M8: warns on reversed Previous/Current chronological order and allows one-click swap', async () => {
    const lesionsApi = {
      getLesionDetails: vi.fn().mockResolvedValue({
        lesion: SAMPLE_LESION,
        records: SAMPLE_RECORDS,
        comparisons: [],
      }),
    };

    renderApp(lesionsApi, [buildLesionDetailRoute('les_abc123')]);
    await waitFor(() => {
      expect(screen.getByText('Baseline photo')).toBeInTheDocument();
    });

    // Select newer record (index 1) as Previous and older record (index 0) as Current
    const selectPrevButtons = screen.getAllByRole('button', { name: /Select as Previous/i });
    const selectCurrButtons = screen.getAllByRole('button', { name: /Select as Current/i });
    fireEvent.click(selectPrevButtons[1]);
    fireEvent.click(selectCurrButtons[0]);

    expect(
      screen.getByText(/selected Previous photograph is newer than the selected Current photograph/i),
    ).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Review & Compare Selected/i })).toBeDisabled();

    fireEvent.click(screen.getByRole('button', { name: /Swap Previous & Current/i }));
    expect(screen.getByRole('button', { name: /Review & Compare Selected/i })).toBeEnabled();
  });

  it('H3: requires explicit confirmation for guided analysis and renders structured report', async () => {
    let resolveAnalyze;
    const analysisResult = {
      lesionId: 'les_abc123',
      previousRecordId: 'rec_001',
      currentRecordId: 'rec_002',
      userConfirmedSameLesion: true,
      analyzedAt: '2026-02-16T12:00:00.000Z',
      completionStatus: 'completed_with_warnings',
      agentSummary: 'Structured educational review finished without diagnostic conclusions.',
      toolsExecuted: [
        'image_quality_tool',
        'historical_record_retrieval_tool',
        'lesion_image_comparison_tool',
        'safety_validation_tool',
        'report_generation_tool',
      ],
      imageQuality: { overall_status: 'acceptable' },
      historicalRecords: {
        status: 'available',
        lesion_id: 'les_abc123',
        message: 'Retrieved 2 authorized historical records.',
        rejected_count: 0,
        records: [
          {
            record_id: 'rec_001',
            recorded_at: '2026-02-01T10:00:00.000Z',
            summary: 'Original baseline photograph.',
            quality_status: 'acceptable',
            image_available: true,
          },
        ],
      },
      lesionComparison: {
        status: 'available',
        reliability: 'unreliable',
        message: 'Alignment failed; treat findings cautiously.',
        limitations: ['Photographic differences do NOT confirm biological change.'],
        longitudinal_details: { alignment: { status: 'failed', inlier_matches: 2 } },
      },
      safetyValidation: { passed: true, warnings: [], rejected_claims: [] },
      finalReport: {
        educational_summary: 'Structured educational review finished without diagnostic conclusions.',
        recommended_next_step: 'Consult a dermatologist for any concern.',
        limitations: ['Computational image analysis is experimental.'],
        unavailable_or_failed_items: [],
      },
      missingInformation: ['No calibrated scale available.'],
      warnings: ['Comparison reliability is unreliable.'],
      disclaimer: 'DermaGuard AI is strictly educational and NOT a medical device.',
    };

    const lesionsApi = {
      getLesionDetails: vi.fn().mockResolvedValue({
        lesion: SAMPLE_LESION,
        records: SAMPLE_RECORDS,
        comparisons: [],
      }),
      requestAgentAnalysis: vi.fn(
        () =>
          new Promise((resolve) => {
            resolveAnalyze = () => resolve(analysisResult);
          }),
      ),
    };

    renderApp(lesionsApi, [buildLesionDetailRoute('les_abc123')]);
    await waitFor(() => expect(screen.getByText('Baseline photo')).toBeInTheDocument());

    fireEvent.click(screen.getAllByRole('button', { name: /Select as Previous/i })[0]);
    fireEvent.click(screen.getAllByRole('button', { name: /Select as Current/i })[1]);

    fireEvent.click(screen.getByRole('button', { name: /Run Guided Analysis/i }));
    const confirmBtn = screen.getByRole('button', { name: /Confirm & Run Guided Analysis/i });
    expect(confirmBtn).toBeDisabled();
    expect(lesionsApi.requestAgentAnalysis).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole('checkbox'));
    expect(confirmBtn).toBeEnabled();

    // Repeated rapid clicks must trigger only a single in-flight request
    fireEvent.click(confirmBtn);
    fireEvent.click(confirmBtn);
    expect(lesionsApi.requestAgentAnalysis).toHaveBeenCalledTimes(1);
    expect(lesionsApi.requestAgentAnalysis).toHaveBeenCalledWith(
      'les_abc123',
      'rec_002',
      {
        previousRecordId: 'rec_001',
        confirmSameLesion: true,
      },
      expect.objectContaining({ signal: expect.any(AbortSignal) }),
    );
    const analyzingButtons = screen.getAllByRole('button', { name: /Analyzing.../i });
    expect(analyzingButtons.length).toBeGreaterThanOrEqual(1);
    for (const btn of analyzingButtons) {
      expect(btn).toBeDisabled();
    }

    resolveAnalyze();
    await waitFor(() => {
      expect(
        screen.getByRole('region', { name: /Guided longitudinal analysis report/i }),
      ).toBeInTheDocument();
      expect(
        screen.getByText(/Structured educational review finished without diagnostic conclusions/i),
      ).toBeInTheDocument();
      expect(screen.getByText(/Retrieved 2 authorized historical records/i)).toBeInTheDocument();
      expect(
        screen.getByText(/Comparison Unreliable — Not Suitable for Visual Trend Review/i),
      ).toBeInTheDocument();
      expect(screen.getByText(/No calibrated scale available/i)).toBeInTheDocument();
      expect(screen.getByText(/NOT a medical device/i)).toBeInTheDocument();
    });
  });

  it('H3: displays unavailable analysis error cleanly and handles auth expiry (401) by clearing global session and redirecting', async () => {
    const authError = new Error('Unauthorized');
    authError.statusCode = 401;

    const lesionsApi = {
      getLesionDetails: vi.fn().mockResolvedValue({
        lesion: SAMPLE_LESION,
        records: SAMPLE_RECORDS,
        comparisons: [],
      }),
      requestAgentAnalysis: vi.fn().mockRejectedValueOnce(authError),
    };

    renderApp(lesionsApi, [buildLesionDetailRoute('les_abc123')]);
    await waitFor(() => expect(screen.getByText('Baseline photo')).toBeInTheDocument());

    fireEvent.click(screen.getAllByRole('button', { name: /Select as Previous/i })[0]);
    fireEvent.click(screen.getAllByRole('button', { name: /Select as Current/i })[1]);
    fireEvent.click(screen.getByRole('button', { name: /Run Guided Analysis/i }));
    fireEvent.click(screen.getByRole('checkbox'));
    fireEvent.click(screen.getByRole('button', { name: /Confirm & Run Guided Analysis/i }));

    await waitFor(() => {
      // M1: ProtectedRoute redirects unauthenticated user to Sign In with clear session-expiry message
      // (NOT the server cookie-removal failure message).
      expect(screen.getByRole('heading', { name: /Sign In/i })).toBeInTheDocument();
      expect(
        screen.getByText('Your session has expired. Please sign in again to run guided analysis.'),
      ).toBeInTheDocument();
      expect(
        screen.queryByText(/server may not have confirmed cookie removal/i),
      ).not.toBeInTheDocument();
    });
  });

  it('L-New-3: does not log out the user on non-401 analysis errors (e.g., 503)', async () => {
    const svcError = new Error('The image analysis service is currently unavailable.');
    svcError.statusCode = 503;

    const lesionsApi = {
      getLesionDetails: vi.fn().mockResolvedValue({
        lesion: SAMPLE_LESION,
        records: SAMPLE_RECORDS,
        comparisons: [],
      }),
      requestAgentAnalysis: vi.fn().mockRejectedValueOnce(svcError),
    };

    renderApp(lesionsApi, [buildLesionDetailRoute('les_abc123')]);
    await waitFor(() => expect(screen.getByText('Baseline photo')).toBeInTheDocument());

    fireEvent.click(screen.getAllByRole('button', { name: /Select as Previous/i })[0]);
    fireEvent.click(screen.getAllByRole('button', { name: /Select as Current/i })[1]);
    fireEvent.click(screen.getByRole('button', { name: /Run Guided Analysis/i }));
    fireEvent.click(screen.getByRole('checkbox'));
    fireEvent.click(screen.getByRole('button', { name: /Confirm & Run Guided Analysis/i }));

    await waitFor(() => {
      expect(screen.getByRole('alert')).toHaveTextContent(/currently unavailable/i);
      expect(screen.getByRole('heading', { name: /Left Forearm Spot/i })).toBeInTheDocument();
    });
  });

  it('L-New-2: discards stale comparison and analysis responses across A -> B -> A navigation and aborts signals', async () => {
    let resolveOriginalAAnalysis;
    let firstAnalysisSignal;
    let resolveOriginalACompare;
    let firstCompareSignal;
    const lesionA = { ...SAMPLE_LESION, lesionId: 'les_A', name: 'Lesion Alpha' };
    const lesionB = { ...SAMPLE_LESION, lesionId: 'les_B', name: 'Lesion Beta' };

    const lesionsApi = {
      getLesionDetails: vi.fn((id) =>
        Promise.resolve({
          lesion: id === 'les_A' ? lesionA : lesionB,
          records: SAMPLE_RECORDS.map((r) => ({ ...r, lesionId: id })),
          comparisons: [],
        }),
      ),
      requestAgentAnalysis: vi.fn((_lesionId, _curr, _body, opts) => {
        if (!firstAnalysisSignal) {
          firstAnalysisSignal = opts?.signal;
        }
        return new Promise((resolve) => {
          resolveOriginalAAnalysis = () =>
            resolve({
              lesionId: 'les_A',
              previousRecordId: 'rec_001',
              currentRecordId: 'rec_002',
              completionStatus: 'completed',
              agentSummary: 'STALE_ABA_ANALYSIS_RESULT',
              historicalRecords: { status: 'empty', records: [], message: 'Empty' },
              lesionComparison: { status: 'unavailable', message: 'Unavailable' },
              safetyValidation: { passed: true, warnings: [], rejected_claims: [] },
              warnings: [],
              missingInformation: [],
              disclaimer: 'Educational only.',
            });
        });
      }),
      requestComparison: vi.fn((_lesionId, _body, opts) => {
        if (!firstCompareSignal) {
          firstCompareSignal = opts?.signal;
        }
        return new Promise((resolve) => {
          resolveOriginalACompare = () =>
            resolve({
              ...UNRELIABLE_COMPARISON,
              comparisonId: 'cmp_STALE_ABA',
              lesionId: 'les_A',
            });
        });
      }),
    };

    const { Link, Route, Routes } = await import('react-router-dom');
    const { LesionDetailPage } = await import('../src/pages/LesionDetailPage.jsx');

    function NavWrapper() {
      return (
        <div>
          <Link to="/lesions/les_A">Nav Lesion A</Link>
          <Link to="/lesions/les_B">Nav Lesion B</Link>
          <Routes>
            <Route path="/lesions/:lesionId" element={<LesionDetailPage />} />
          </Routes>
        </div>
      );
    }

    render(
      <AppProvider authApi={makeAuthApi()} lesionsApi={lesionsApi}>
        <MemoryRouter initialEntries={['/lesions/les_A']}>
          <NavWrapper />
        </MemoryRouter>
      </AppProvider>,
    );

    // 1. Start guided analysis on Lesion A
    await waitFor(() => expect(screen.getByRole('heading', { name: /Lesion Alpha/i })).toBeInTheDocument());
    fireEvent.click(screen.getAllByRole('button', { name: /Select as Previous/i })[0]);
    fireEvent.click(screen.getAllByRole('button', { name: /Select as Current/i })[1]);
    fireEvent.click(screen.getByRole('button', { name: /Run Guided Analysis/i }));
    fireEvent.click(screen.getByRole('checkbox'));
    fireEvent.click(screen.getByRole('button', { name: /Confirm & Run Guided Analysis/i }));
    await waitFor(() => expect(lesionsApi.requestAgentAnalysis).toHaveBeenCalledTimes(1));

    // 2. Navigate A -> B -> A
    fireEvent.click(screen.getByRole('link', { name: /Nav Lesion B/i }));
    await waitFor(() => expect(screen.getByRole('heading', { name: /Lesion Beta/i })).toBeInTheDocument());
    expect(firstAnalysisSignal?.aborted).toBe(true);

    fireEvent.click(screen.getByRole('link', { name: /Nav Lesion A/i }));
    await waitFor(() => expect(screen.getByRole('heading', { name: /Lesion Alpha/i })).toBeInTheDocument());

    // 3. Resolve original A analysis request — MUST NOT overwrite new A view!
    resolveOriginalAAnalysis();
    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /Lesion Alpha/i })).toBeInTheDocument();
      expect(screen.queryByText(/STALE_ABA_ANALYSIS_RESULT/i)).not.toBeInTheDocument();
    });

    // 4. Repeat A -> B -> A for direct comparison
    fireEvent.click(screen.getAllByRole('button', { name: /Select as Previous/i })[0]);
    fireEvent.click(screen.getAllByRole('button', { name: /Select as Current/i })[1]);
    fireEvent.click(screen.getByRole('button', { name: /Review & Compare Selected/i }));
    fireEvent.click(screen.getByRole('checkbox'));
    fireEvent.click(screen.getByRole('button', { name: /Confirm & Compare Images/i }));
    await waitFor(() => expect(lesionsApi.requestComparison).toHaveBeenCalledTimes(1));

    fireEvent.click(screen.getByRole('link', { name: /Nav Lesion B/i }));
    await waitFor(() => expect(screen.getByRole('heading', { name: /Lesion Beta/i })).toBeInTheDocument());
    expect(firstCompareSignal?.aborted).toBe(true);

    fireEvent.click(screen.getByRole('link', { name: /Nav Lesion A/i }));
    await waitFor(() => expect(screen.getByRole('heading', { name: /Lesion Alpha/i })).toBeInTheDocument());

    resolveOriginalACompare();
    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /Lesion Alpha/i })).toBeInTheDocument();
      expect(screen.queryByText(/cmp_STALE_ABA/i)).not.toBeInTheDocument();
    });
  });

  it('L2: aborts upload on navigation/unmount, prevents A -> B -> A upload race, and handles 401 vs 503', async () => {
    let resolveUploadA;
    let uploadSignalA;
    const lesionA = { ...SAMPLE_LESION, lesionId: 'les_A', name: 'Lesion Alpha' };
    const lesionB = { ...SAMPLE_LESION, lesionId: 'les_B', name: 'Lesion Beta' };
    const fakeFile = new File([new Uint8Array([0x89, 0x50, 0x4e, 0x47])], 'shot.png', {
      type: 'image/png',
    });

    const lesionsApi = {
      getLesionDetails: vi.fn((id) =>
        Promise.resolve({
          lesion: id === 'les_A' ? lesionA : lesionB,
          records: SAMPLE_RECORDS.map((r) => ({ ...r, lesionId: id })),
          comparisons: [],
        }),
      ),
      addImageRecord: vi.fn((_lesionId, _payload, opts) => {
        if (!uploadSignalA) uploadSignalA = opts?.signal;
        return new Promise((resolve) => {
          resolveUploadA = () =>
            resolve({
              lesion: lesionA,
              record: {
                ...SAMPLE_RECORDS[0],
                recordId: 'rec_STALE_UPLOAD_A',
                lesionId: 'les_A',
                notes: 'STALE_UPLOAD_A_NOTE',
              },
              warnings: [],
            });
        });
      }),
    };

    const { Link, Route, Routes } = await import('react-router-dom');
    const { LesionDetailPage } = await import('../src/pages/LesionDetailPage.jsx');

    function NavWrapper() {
      return (
        <div>
          <Link to="/lesions/les_A">Nav A</Link>
          <Link to="/lesions/les_B">Nav B</Link>
          <Routes>
            <Route path="/lesions/:lesionId" element={<LesionDetailPage />} />
          </Routes>
        </div>
      );
    }

    const { unmount } = render(
      <AppProvider authApi={makeAuthApi()} lesionsApi={lesionsApi}>
        <MemoryRouter initialEntries={['/lesions/les_A']}>
          <NavWrapper />
        </MemoryRouter>
      </AppProvider>,
    );

    await waitFor(() => expect(screen.getByRole('heading', { name: /Lesion Alpha/i })).toBeInTheDocument());
    fireEvent.change(screen.getByLabelText(/Photograph \*/i), { target: { files: [fakeFile] } });
    fireEvent.click(screen.getByRole('button', { name: /Upload Image Record/i }));
    await waitFor(() => expect(lesionsApi.addImageRecord).toHaveBeenCalledTimes(1));

    // Navigate A -> B -> A; first upload signal must abort
    fireEvent.click(screen.getByRole('link', { name: /Nav B/i }));
    await waitFor(() => expect(screen.getByRole('heading', { name: /Lesion Beta/i })).toBeInTheDocument());
    expect(uploadSignalA?.aborted).toBe(true);
    expect(screen.getByRole('button', { name: /Upload Image Record/i })).toBeEnabled();

    fireEvent.click(screen.getByRole('link', { name: /Nav A/i }));
    await waitFor(() => expect(screen.getByRole('heading', { name: /Lesion Alpha/i })).toBeInTheDocument());
    resolveUploadA();
    await waitFor(() => {
      expect(screen.queryByText(/STALE_UPLOAD_A_NOTE/i)).not.toBeInTheDocument();
    });

    // Unmount during pending upload aborts cleanly
    let unmountSignal;
    lesionsApi.addImageRecord.mockImplementationOnce((_id, _payload, opts) => {
      unmountSignal = opts?.signal;
      return new Promise(() => {});
    });
    fireEvent.change(screen.getByLabelText(/Photograph \*/i), { target: { files: [fakeFile] } });
    fireEvent.click(screen.getByRole('button', { name: /Upload Image Record/i }));
    await waitFor(() => expect(unmountSignal).toBeDefined());
    unmount();
    expect(unmountSignal.aborted).toBe(true);

    // 503 keeps session active and displays error alert
    const err503 = new Error('Upload service unavailable.');
    err503.statusCode = 503;
    const api503 = {
      getLesionDetails: vi.fn().mockResolvedValue({
        lesion: SAMPLE_LESION,
        records: SAMPLE_RECORDS,
        comparisons: [],
      }),
      addImageRecord: vi.fn().mockRejectedValueOnce(err503),
    };
    const r503 = renderApp(api503, [buildLesionDetailRoute('les_abc123')]);
    await waitFor(() => expect(screen.getByText('Baseline photo')).toBeInTheDocument());
    fireEvent.change(screen.getByLabelText(/Photograph \*/i), { target: { files: [fakeFile] } });
    fireEvent.click(screen.getByRole('button', { name: /Upload Image Record/i }));
    await waitFor(() => {
      expect(screen.getByRole('alert')).toHaveTextContent(/Upload service unavailable/i);
      expect(screen.getByRole('heading', { name: /Left Forearm Spot/i })).toBeInTheDocument();
    });
    r503.unmount();

    // 401 clears global auth state and shows exact session-expiry notice
    const err401 = new Error('Unauthorized');
    err401.statusCode = 401;
    const api401 = {
      getLesionDetails: vi.fn().mockResolvedValue({
        lesion: SAMPLE_LESION,
        records: SAMPLE_RECORDS,
        comparisons: [],
      }),
      addImageRecord: vi.fn().mockRejectedValueOnce(err401),
    };
    renderApp(api401, [buildLesionDetailRoute('les_abc123')]);
    await waitFor(() => expect(screen.getByText('Baseline photo')).toBeInTheDocument());
    fireEvent.change(screen.getByLabelText(/Photograph \*/i), { target: { files: [fakeFile] } });
    fireEvent.click(screen.getByRole('button', { name: /Upload Image Record/i }));
    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /Sign In/i })).toBeInTheDocument();
      expect(
        screen.getByText('Your session has expired. Please sign in again.'),
      ).toBeInTheDocument();
    });
  });

  it('Task 2: preserves form inputs on abort or missing result.record and resets only after genuine success', async () => {
    const fakeFile = new File(['pngdata'], 'followup.png', { type: 'image/png' });
    const abortErr = new Error('canceled');
    abortErr.name = 'AbortError';

    const lesionsApi = {
      getLesionDetails: vi.fn().mockResolvedValue({
        lesion: SAMPLE_LESION,
        records: SAMPLE_RECORDS,
        comparisons: [],
      }),
      addImageRecord: vi
        .fn()
        // 1. Aborted upload on same lesion -> no alert, no success notice, inputs preserved
        .mockRejectedValueOnce(abortErr)
        // 2. 2xx response lacking result.record -> safe error shown, no success notice, inputs preserved
        .mockResolvedValueOnce({ lesion: SAMPLE_LESION, warnings: [] })
        // 3. Genuine success with record -> timeline updated, notice shown, inputs reset
        .mockResolvedValueOnce({
          lesion: SAMPLE_LESION,
          record: {
            ...SAMPLE_RECORDS[0],
            recordId: 'rec_saved_003',
            notes: 'Verified saved upload',
          },
          warnings: [],
        }),
    };

    renderApp(lesionsApi, [buildLesionDetailRoute('les_abc123')]);
    await waitFor(() => expect(screen.getByText('Baseline photo')).toBeInTheDocument());

    const fileInput = screen.getByLabelText(/Photograph \*/i);
    const noteInput = screen.getByLabelText(/Note \(optional\)/i);
    fireEvent.change(fileInput, { target: { files: [fakeFile] } });
    fireEvent.change(noteInput, { target: { value: 'Keep my typed note' } });

    // 1. Abort
    fireEvent.click(screen.getByRole('button', { name: /Upload Image Record/i }));
    await waitFor(() => expect(lesionsApi.addImageRecord).toHaveBeenCalledTimes(1));
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(screen.queryByText(/New historical photograph saved/i)).not.toBeInTheDocument();
    expect(noteInput).toHaveValue('Keep my typed note');

    // 2. Missing result.record
    fireEvent.click(screen.getByRole('button', { name: /Upload Image Record/i }));
    await waitFor(() =>
      expect(screen.getByRole('alert')).toHaveTextContent(/did not return a saved image record/i),
    );
    expect(screen.queryByText(/New historical photograph saved/i)).not.toBeInTheDocument();
    expect(noteInput).toHaveValue('Keep my typed note');

    // 3. Genuine success
    fireEvent.click(screen.getByRole('button', { name: /Upload Image Record/i }));
    await waitFor(() => {
      expect(screen.getByText(/New historical photograph saved/i)).toBeInTheDocument();
      expect(screen.getByText('Verified saved upload')).toBeInTheDocument();
    });
    expect(noteInput).toHaveValue('');
  });

  it('H3: discards stale in-flight guided analysis response after navigating to another lesion', async () => {
    let resolveLesionAAnalysis;
    const lesionA = { ...SAMPLE_LESION, lesionId: 'les_A', name: 'Lesion Alpha' };
    const lesionB = { ...SAMPLE_LESION, lesionId: 'les_B', name: 'Lesion Beta' };

    const lesionsApi = {
      getLesionDetails: vi.fn((id) =>
        Promise.resolve({
          lesion: id === 'les_A' ? lesionA : lesionB,
          records: SAMPLE_RECORDS.map((r) => ({ ...r, lesionId: id })),
          comparisons: [],
        }),
      ),
      requestAgentAnalysis: vi.fn(
        () =>
          new Promise((resolve) => {
            resolveLesionAAnalysis = () =>
              resolve({
                lesionId: 'les_A',
                previousRecordId: 'rec_001',
                currentRecordId: 'rec_002',
                completionStatus: 'completed',
                agentSummary: 'STALE ALPHA ANALYSIS TEXT',
                historicalRecords: { status: 'empty', records: [], message: 'Empty' },
                lesionComparison: { status: 'unavailable', message: 'Unavailable' },
                safetyValidation: { passed: true, warnings: [], rejected_claims: [] },
                warnings: [],
                missingInformation: [],
                disclaimer: 'Educational only.',
              });
          }),
      ),
    };

    const { Link, Route, Routes } = await import('react-router-dom');
    const { LesionDetailPage } = await import('../src/pages/LesionDetailPage.jsx');

    function NavWrapper() {
      return (
        <div>
          <Link to="/lesions/les_B">Switch To Lesion B</Link>
          <Routes>
            <Route path="/lesions/:lesionId" element={<LesionDetailPage />} />
          </Routes>
        </div>
      );
    }

    render(
      <AppProvider authApi={makeAuthApi()} lesionsApi={lesionsApi}>
        <MemoryRouter initialEntries={['/lesions/les_A']}>
          <NavWrapper />
        </MemoryRouter>
      </AppProvider>,
    );

    await waitFor(() => expect(screen.getByRole('heading', { name: /Lesion Alpha/i })).toBeInTheDocument());
    fireEvent.click(screen.getAllByRole('button', { name: /Select as Previous/i })[0]);
    fireEvent.click(screen.getAllByRole('button', { name: /Select as Current/i })[1]);
    fireEvent.click(screen.getByRole('button', { name: /Run Guided Analysis/i }));
    fireEvent.click(screen.getByRole('checkbox'));
    fireEvent.click(screen.getByRole('button', { name: /Confirm & Run Guided Analysis/i }));

    await waitFor(() => expect(lesionsApi.requestAgentAnalysis).toHaveBeenCalledTimes(1));

    // Navigate to Lesion B BEFORE Lesion A's analysis resolves
    fireEvent.click(screen.getByRole('link', { name: /Switch To Lesion B/i }));
    await waitFor(() => expect(screen.getByRole('heading', { name: /Lesion Beta/i })).toBeInTheDocument());

    resolveLesionAAnalysis();
    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /Lesion Beta/i })).toBeInTheDocument();
      expect(screen.queryByText(/STALE ALPHA ANALYSIS TEXT/i)).not.toBeInTheDocument();
    });
  });

  it('uses 120s timeout on requestAgentAnalysis and surfaces safe timeout error while keeping session and confirmation intact', async () => {
    const { createLesionsApi } = await import('../src/features/lesions/api/lesionsApi.js');
    const postSpy = vi.fn().mockResolvedValue({ data: { data: { analysis: { completionStatus: 'completed' } } } });
    const api = createLesionsApi(() => ({ post: postSpy }));
    await api.requestAgentAnalysis('les_1', 'rec_2', {
      previousRecordId: 'rec_1',
      confirmSameLesion: true,
    });
    expect(postSpy).toHaveBeenCalledTimes(1);
    expect(postSpy.mock.calls[0][2]).toEqual({ timeout: 120000 });

    const timeoutErr = new Error('Guided analysis timed out before completing. Please try again shortly.');
    timeoutErr.statusCode = 503;
    timeoutErr.code = 'AGENT_SERVICE_TIMEOUT';
    const lesionsApi = {
      getLesionDetails: vi.fn().mockResolvedValue({
        lesion: SAMPLE_LESION,
        records: SAMPLE_RECORDS,
        comparisons: [],
      }),
      requestAgentAnalysis: vi.fn().mockRejectedValueOnce(timeoutErr),
    };

    renderApp(lesionsApi, [buildLesionDetailRoute('les_abc123')]);
    await waitFor(() => expect(screen.getByText('Baseline photo')).toBeInTheDocument());
    fireEvent.click(screen.getAllByRole('button', { name: /Select as Previous/i })[0]);
    fireEvent.click(screen.getAllByRole('button', { name: /Select as Current/i })[1]);
    fireEvent.click(screen.getByRole('button', { name: /Run Guided Analysis/i }));
    fireEvent.click(screen.getByRole('checkbox'));
    fireEvent.click(screen.getByRole('button', { name: /Confirm & Run Guided Analysis/i }));

    await waitFor(() => {
      expect(screen.getByRole('alert')).toHaveTextContent(/timed out before completing/i);
      expect(screen.getByRole('heading', { name: /Left Forearm Spot/i })).toBeInTheDocument();
    });

    // Close modal and reopen: retry must still require explicit same-lesion confirmation
    fireEvent.click(screen.getByRole('button', { name: /^Cancel$/i }));
    fireEvent.click(screen.getByRole('button', { name: /^Run Guided Analysis$/i }));
    expect(screen.getByRole('button', { name: /Confirm & Run Guided Analysis/i })).toBeDisabled();
  });
});
