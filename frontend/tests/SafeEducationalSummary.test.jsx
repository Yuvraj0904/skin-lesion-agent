import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { AgentAnalysisResultView } from '../src/features/lesions/components/AgentAnalysisResultView.jsx';
import {
  SafeEducationalSummary,
  formatSimpleLatex,
} from '../src/features/lesions/components/SafeEducationalSummary.jsx';

describe('D-08 — SafeEducationalSummary Markdown & Math Rendering', () => {
  it('renders Markdown headings (#, ##, ###) cleanly without raw hashes', () => {
    const md = '# Top Title\n## Section Header\n### Subsection Header';
    const { container } = render(<SafeEducationalSummary text={md} />);

    expect(screen.getByText('Top Title')).toBeInTheDocument();
    expect(screen.getByText('Section Header')).toBeInTheDocument();
    expect(screen.getByText('Subsection Header')).toBeInTheDocument();
    expect(container.textContent).not.toContain('#');
  });

  it('renders bold, italic, and inline code formatting', () => {
    const md = 'This is **important**, *experimental*, and uses `lab_border_delta_e_otsu_v1`.';
    const { container } = render(<SafeEducationalSummary text={md} />);

    expect(container.querySelector('strong')).toHaveTextContent('important');
    expect(container.querySelector('em')).toHaveTextContent('experimental');
    expect(container.querySelector('code')).toHaveTextContent('lab_border_delta_e_otsu_v1');
  });

  it('renders unordered and ordered lists accurately', () => {
    const md = [
      '- First observation',
      '* Second observation',
      '',
      '1. Check lighting',
      '2. Consult a clinician',
    ].join('\n');
    const { container } = render(<SafeEducationalSummary text={md} />);

    const ulItems = container.querySelectorAll('ul > li');
    const olItems = container.querySelectorAll('ol > li');
    expect(ulItems).toHaveLength(2);
    expect(olItems).toHaveLength(2);
    expect(ulItems[0]).toHaveTextContent('First observation');
    expect(ulItems[1]).toHaveTextContent('Second observation');
    expect(olItems[0]).toHaveTextContent('Check lighting');
    expect(olItems[1]).toHaveTextContent('Consult a clinician');
  });

  it('converts simple LaTeX math notation and preserves Unicode math cleanly', () => {
    expect(formatSimpleLatex('\\Delta E')).toBe('Δ E');
    expect(formatSimpleLatex('\\pm 4.6')).toBe('± 4.6');
    expect(formatSimpleLatex('10\\text{ px}^2')).toBe('10 px²');
    expect(formatSimpleLatex('12.5^\\circ')).toBe('12.5°');

    const md = 'Mean ΔE is $\\Delta E$ = 6.15 ($\\pm 4.6$), area \\(x^2\\).';
    render(<SafeEducationalSummary text={md} />);
    expect(screen.getByText('Δ E')).toBeInTheDocument();
    expect(screen.getByText('± 4.6')).toBeInTheDocument();
    expect(screen.getByText('x²')).toBeInTheDocument();
  });

  it('handles empty and whitespace-only summaries gracefully', () => {
    const { rerender } = render(<SafeEducationalSummary text="" />);
    expect(
      screen.getByText('Educational analysis completed without additional narrative text.'),
    ).toBeInTheDocument();

    rerender(<SafeEducationalSummary text={'   \n  '} />);
    expect(
      screen.getByText('Educational analysis completed without additional narrative text.'),
    ).toBeInTheDocument();
  });

  it('renders plain-text summaries cleanly with preserved line breaks', () => {
    const { container } = render(<SafeEducationalSummary text={'Line one\nLine two'} />);
    expect(container.querySelector('br')).toBeInTheDocument();
    expect(container.textContent).toContain('Line one');
    expect(container.textContent).toContain('Line two');
  });

  it('treats malicious HTML and script tags as inert text without injecting elements', () => {
    const xss =
      'Safe text <script>window.__xss=1</script> <img src="x" onerror="window.__xss=2" /> <svg onload="window.__xss=3"></svg>';
    const { container } = render(<SafeEducationalSummary text={xss} />);

    expect(container.querySelector('script')).toBeNull();
    expect(container.querySelector('img')).toBeNull();
    expect(container.querySelector('svg')).toBeNull();
    expect(window.__xss).toBeUndefined();
    expect(container.textContent).toContain('<script>');
  });

  it('does not render unsafe or untrusted links as active anchor elements', () => {
    const md =
      'See [JS Link](javascript:alert(1)), [Data Link](data:text/html,hi), and [External](https://evil.example).';
    const { container } = render(<SafeEducationalSummary text={md} />);

    expect(container.querySelectorAll('a')).toHaveLength(0);
    expect(container.textContent).toContain('JS Link');
    expect(container.textContent).toContain('Data Link');
    expect(container.textContent).toContain('External');
  });

  it('keeps warnings, limitations, and disclaimer visible in AgentAnalysisResultView', () => {
    const analysis = {
      lesionId: 'les_1',
      previousRecordId: 'rec_1',
      currentRecordId: 'rec_2',
      completionStatus: 'completed_with_warnings',
      imageQuality: { overall_status: 'fair' },
      safetyValidation: { passed: true, rejected_claims: [] },
      warnings: ['Potentially uneven illumination detected.'],
      missingInformation: [],
      toolsExecuted: ['image_quality_tool', 'report_generation_tool'],
      finalReport: {
        educational_summary: '### Summary\nMean difference: $\\Delta E$ = 6.15\n- Item one',
        recommended_next_step: 'Consult a qualified dermatologist.',
        limitations: ['Experimental computational observations only.'],
        unavailable_or_failed_items: [],
      },
      disclaimer: 'DermaGuard AI is NOT a medical device.',
    };

    render(<AgentAnalysisResultView analysis={analysis} />);

    expect(screen.getByText('Summary')).toBeInTheDocument();
    expect(screen.getByText('Δ E')).toBeInTheDocument();
    expect(screen.getByText('Item one')).toBeInTheDocument();
    expect(screen.getByText('Potentially uneven illumination detected.')).toBeInTheDocument();
    expect(screen.getByText('Experimental computational observations only.')).toBeInTheDocument();
    expect(screen.getByText('Consult a qualified dermatologist.')).toBeInTheDocument();
    expect(screen.getByText('DermaGuard AI is NOT a medical device.')).toBeInTheDocument();
  });
});
