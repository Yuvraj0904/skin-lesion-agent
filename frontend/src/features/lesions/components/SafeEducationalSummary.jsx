import { Fragment } from 'react';

const EMPTY_SUMMARY_FALLBACK =
  'Educational analysis completed without additional narrative text.';

const LATEX_COMMAND_MAP = Object.freeze({
  '\\Delta': 'Δ',
  '\\delta': 'δ',
  '\\alpha': 'α',
  '\\beta': 'β',
  '\\gamma': 'γ',
  '\\sigma': 'σ',
  '\\mu': 'μ',
  '\\theta': 'θ',
  '\\lambda': 'λ',
  '\\pi': 'π',
  '\\pm': '±',
  '\\mp': '∓',
  '\\approx': '≈',
  '\\leq': '≤',
  '\\le': '≤',
  '\\geq': '≥',
  '\\ge': '≥',
  '\\neq': '≠',
  '\\ne': '≠',
  '\\times': '×',
  '\\cdot': '·',
  '\\div': '÷',
  '\\degree': '°',
  '\\circ': '°',
  '\\rightarrow': '→',
  '\\leftarrow': '←',
  '\\to': '→',
});

/**
 * Safely convert simple LaTeX math expressions to readable Unicode text.
 * Never evaluates expressions or emits raw HTML.
 */
export function formatSimpleLatex(expr) {
  let out = String(expr || '').trim();
  // Unwrap simple \text{...} / \mathrm{...} commands
  out = out.replace(/\\(?:text|mathrm)\{([^{}]*)\}/g, '$1');
  // Replace degree superscripts first
  out = out.replace(/\^\s*\{\s*\\circ\s*\}/g, '°').replace(/\^\\circ/g, '°');
  // Replace common LaTeX commands on token boundaries
  for (const [cmd, symbol] of Object.entries(LATEX_COMMAND_MAP)) {
    const escaped = cmd.replace(/\\/g, '\\\\');
    out = out.replace(new RegExp(`${escaped}(?![a-zA-Z])`, 'g'), symbol);
  }
  // Simple superscripts
  out = out.replace(/\^2(?![0-9a-zA-Z])/g, '²').replace(/\^3(?![0-9a-zA-Z])/g, '³');
  // Strip redundant spacing backslashes/braces left around single tokens
  out = out.replace(/\\[,;! ]/g, ' ').replace(/\s{2,}/g, ' ').trim();
  return out;
}

// Ordered inline tokenizer: inline code, inline math ($...$ or \(...\)),
// markdown link [label](url) (rendered as inert text only!), bold, italic.
const INLINE_TOKEN_SOURCE =
  '(`[^`\\n]+`|\\$[^$\\n]+\\$|\\\\\\([^()\\n]+\\\\\\)|\\[[^\\]\\n]+\\]\\([^)\\n]+\\)|\\*\\*[^*\\n]+\\*\\*|__[^_\\n]+__|(?<!\\*)\\*[^*\\n]+\\*(?!\\*)|(?<!\\w)_[^_\\n]+_(?!\\w))';

function renderInline(text, keyPrefix) {
  const input = String(text || '');
  if (!input) {
    return null;
  }

  // Use a fresh RegExp per call so recursive inline formatting never resets a shared lastIndex.
  const inlineRegex = new RegExp(INLINE_TOKEN_SOURCE, 'g');
  const parts = [];
  let lastIndex = 0;
  let match;
  let tokenIdx = 0;

  while ((match = inlineRegex.exec(input)) !== null) {
    if (match.index > lastIndex) {
      parts.push(input.slice(lastIndex, match.index));
    }
    const token = match[0];
    const key = `${keyPrefix}-t${tokenIdx++}`;

    if (token.startsWith('`') && token.endsWith('`')) {
      parts.push(
        <code
          key={key}
          className="rounded bg-slate-800/90 px-1 py-0.5 font-mono text-[12px] text-indigo-200"
        >
          {token.slice(1, -1)}
        </code>,
      );
    } else if (
      (token.startsWith('$') && token.endsWith('$')) ||
      (token.startsWith('\\(') && token.endsWith('\\)'))
    ) {
      const inner = token.startsWith('$') ? token.slice(1, -1) : token.slice(2, -2);
      parts.push(
        <span
          key={key}
          className="inline rounded bg-slate-800/60 px-1 font-mono text-[13px] text-indigo-200"
        >
          {formatSimpleLatex(inner)}
        </span>,
      );
    } else if (token.startsWith('[') && token.includes('](') && token.endsWith(')')) {
      // Security: never render untrusted/unsafe links as active <a> elements.
      const splitIdx = token.indexOf('](');
      const label = token.slice(1, splitIdx);
      parts.push(<span key={key}>{label}</span>);
    } else if (
      (token.startsWith('**') && token.endsWith('**')) ||
      (token.startsWith('__') && token.endsWith('__'))
    ) {
      parts.push(
        <strong key={key} className="font-semibold text-white">
          {renderInline(token.slice(2, -2), key)}
        </strong>,
      );
    } else if (
      (token.startsWith('*') && token.endsWith('*')) ||
      (token.startsWith('_') && token.endsWith('_'))
    ) {
      parts.push(
        <em key={key} className="italic text-slate-200">
          {renderInline(token.slice(1, -1), key)}
        </em>,
      );
    } else {
      parts.push(token);
    }

    lastIndex = match.index + token.length;
  }

  if (lastIndex < input.length) {
    parts.push(input.slice(lastIndex));
  }

  return parts.length === 1 ? parts[0] : parts;
}

function parseMarkdownBlocks(rawText) {
  const lines = String(rawText || '').replace(/\r\n?/g, '\n').split('\n');
  const blocks = [];
  let i = 0;

  while (i < lines.length) {
    const rawLine = lines[i];
    const trimmed = rawLine.trim();

    if (!trimmed) {
      i += 1;
      continue;
    }

    // Horizontal rule
    if (/^(?:---+|\*\*\*+)$/.test(trimmed)) {
      blocks.push({ type: 'hr' });
      i += 1;
      continue;
    }

    // Headings (#, ##, ###)
    const headingMatch = trimmed.match(/^(#{1,3})\s+(.+)$/);
    if (headingMatch) {
      blocks.push({
        type: 'heading',
        level: headingMatch[1].length,
        text: headingMatch[2].trim(),
      });
      i += 1;
      continue;
    }

    // Unordered list (- , * , + )
    if (/^[-*+]\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^[-*+]\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^[-*+]\s+/, ''));
        i += 1;
      }
      blocks.push({ type: 'ul', items });
      continue;
    }

    // Ordered list (1. , 2. )
    if (/^\d+\.\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^\d+\.\s+/, ''));
        i += 1;
      }
      blocks.push({ type: 'ol', items });
      continue;
    }

    // Paragraph (preserve internal line breaks)
    const paraLines = [];
    while (i < lines.length) {
      const t = lines[i].trim();
      if (
        !t ||
        /^(?:---+|\*\*\*+)$/.test(t) ||
        /^#{1,3}\s+/.test(t) ||
        /^[-*+]\s+/.test(t) ||
        /^\d+\.\s+/.test(t)
      ) {
        break;
      }
      paraLines.push(lines[i].trim());
      i += 1;
    }
    blocks.push({ type: 'p', lines: paraLines });
  }

  return blocks;
}

/**
 * Safely renders LLM-generated educational summaries using pure React elements.
 * - Zero dangerouslySetInnerHTML / raw HTML injection.
 * - Disables unsafe and untrusted active links.
 * - Supports headings (#/##/###), bold, italic, inline code, lists, rules, and simple LaTeX math.
 */
export function SafeEducationalSummary({ text }) {
  const normalized = typeof text === 'string' ? text.trim() : '';
  if (!normalized) {
    return (
      <p className="mt-2 text-sm leading-relaxed text-slate-300">
        {EMPTY_SUMMARY_FALLBACK}
      </p>
    );
  }

  const blocks = parseMarkdownBlocks(normalized);

  return (
    <div className="mt-2 space-y-2.5 text-sm leading-relaxed text-slate-100">
      {blocks.map((block, idx) => {
        const key = `b${idx}`;
        if (block.type === 'hr') {
          return <hr key={key} className="border-slate-800" />;
        }
        if (block.type === 'heading') {
          if (block.level === 1) {
            return (
              <h4 key={key} className="pt-1 text-base font-bold text-white">
                {renderInline(block.text, key)}
              </h4>
            );
          }
          if (block.level === 2) {
            return (
              <h4 key={key} className="pt-1 text-sm font-bold text-slate-100">
                {renderInline(block.text, key)}
              </h4>
            );
          }
          return (
            <h5
              key={key}
              className="pt-1 text-xs font-semibold uppercase tracking-wide text-indigo-200"
            >
              {renderInline(block.text, key)}
            </h5>
          );
        }
        if (block.type === 'ul') {
          return (
            <ul key={key} className="list-disc space-y-1 pl-5 text-sm text-slate-100">
              {block.items.map((item, j) => (
                <li key={`${key}-li${j}`}>{renderInline(item, `${key}-li${j}`)}</li>
              ))}
            </ul>
          );
        }
        if (block.type === 'ol') {
          return (
            <ol key={key} className="list-decimal space-y-1 pl-5 text-sm text-slate-100">
              {block.items.map((item, j) => (
                <li key={`${key}-li${j}`}>{renderInline(item, `${key}-li${j}`)}</li>
              ))}
            </ol>
          );
        }
        return (
          <p key={key} className="break-words text-sm leading-relaxed text-slate-100">
            {block.lines.map((line, j) => (
              <Fragment key={`${key}-l${j}`}>
                {j > 0 ? <br /> : null}
                {renderInline(line, `${key}-l${j}`)}
              </Fragment>
            ))}
          </p>
        );
      })}
    </div>
  );
}
