import {
  Children,
  Fragment,
  isValidElement,
  useCallback,
  useMemo,
  useState,
  type ComponentPropsWithoutRef,
  type ReactNode,
} from 'react';
import ReactMarkdown, { type Components } from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { BookOpen, FileText } from 'lucide-react';
import { useWorkspace } from '../hooks/useWorkspace';
import type { CitationResponse } from '../types/api';

const CITATION_GROUP_RE = /\[(\d+(?:[\s,;]+\d+)*)\]/g;
const CODE_SEGMENT_RE = /(```[\s\S]*?```|`[^`\n]+`)/g;
const PAREN_SEGMENT_RE = /\(([^()\n]+)\)/g;
const SENTENCE_BOUNDARY_RE = /([.!?]+(?:\s+|$))/g;

const SUPERSCRIPT_DIGITS: Record<string, string> = {
  '0': '⁰',
  '1': '¹',
  '2': '²',
  '3': '³',
  '4': '⁴',
  '5': '⁵',
  '6': '⁶',
  '7': '⁷',
  '8': '⁸',
  '9': '⁹',
};

function toSuperscript(num: number): string {
  return String(num)
    .split('')
    .map((ch) => SUPERSCRIPT_DIGITS[ch] ?? ch)
    .join('');
}

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function cleanParentheticalCitations(
  content: string,
  citations: CitationResponse[],
): string {
  if (citations.length === 0 || !content.includes('(')) {
    return content;
  }

  const titles = Array.from(
    new Set(
      citations
        .map((c) => c.document_title.trim())
        .filter((t) => t.length > 0),
    ),
  ).sort((a, b) => b.length - a.length);

  if (titles.length === 0) {
    return content;
  }

  const escapedTitles = titles.map(escapeRegExp).join('|');
  const innerCitationRe = new RegExp(
    `^\\s*(?:sources?\\s*:\\s*)?["'“]?(${escapedTitles})["'”]?(?:\\s*,\\s*(?:pages?|pp?\\.?)\\s*([0-9][0-9,\\s–-]*))?\\s*$`,
    'i',
  );

  const resolveIndices = (matchedTitle: string, pagesRaw?: string): number[] => {
    const normTitle = matchedTitle.trim().toLowerCase();
    const indices: number[] = [];
    const seen = new Set<number>();

    const addIdx = (idx: number) => {
      if (!seen.has(idx)) {
        seen.add(idx);
        indices.push(idx);
      }
    };

    if (pagesRaw) {
      const pageNums = (pagesRaw.match(/\d+/g) ?? []).map((n) => Number(n));
      for (const pageNum of pageNums) {
        const hit = citations.find(
          (c) =>
            c.document_title.trim().toLowerCase() === normTitle &&
            c.page_number === pageNum,
        );
        if (hit) {
          addIdx(hit.evidence_index);
        }
      }
      return indices;
    }

    const firstHit = citations.find(
      (c) => c.document_title.trim().toLowerCase() === normTitle,
    );
    if (firstHit) {
      addIdx(firstHit.evidence_index);
    }
    return indices;
  };

  const cleanTextSegment = (segment: string): string => {
    const replaced = segment.replace(
      PAREN_SEGMENT_RE,
      (fullMatch, inner: string, offset: number) => {
        const match = innerCitationRe.exec(inner);
        if (!match) {
          return fullMatch;
        }

        const matchedTitle = match[1];
        const pagesRaw = match[2];
        const indices = resolveIndices(matchedTitle, pagesRaw);
        if (indices.length === 0) {
          return '';
        }

        const before = segment.slice(0, offset);
        const after = segment.slice(offset + fullMatch.length);
        const adjacentNums = new Set<number>();

        const beforeMatch = /\[(\d+)\]\s*$/.exec(before);
        if (beforeMatch) adjacentNums.add(Number(beforeMatch[1]));
        const afterMatch = /^\s*\[(\d+)\]/.exec(after);
        if (afterMatch) adjacentNums.add(Number(afterMatch[1]));

        const remaining = indices.filter((idx) => !adjacentNums.has(idx));
        if (remaining.length === 0) {
          return '';
        }
        return remaining.map((idx) => `[${idx}]`).join(' ');
      },
    );

    return replaced
      .replace(/(\[\d+\])(?:\s*\1)+/g, '$1')
      .replace(/[ \t]+([.,;:!?])/g, '$1')
      .replace(/[ \t]{2,}/g, ' ');
  };

  const segments = content.split(CODE_SEGMENT_RE);
  return segments
    .map((seg, i) => (i % 2 === 1 ? seg : cleanTextSegment(seg)))
    .join('')
    .trim();
}

type InlinePiece =
  | { kind: 'text'; value: string }
  | { kind: 'cite'; indices: number[]; raw: string }
  | { kind: 'node'; node: ReactNode };

function isCodeElement(node: ReactNode): boolean {
  if (!isValidElement(node)) return false;
  return node.type === 'code' || node.type === 'pre';
}

function parseGroupIndices(
  inner: string,
  citationsByIndex: Map<number, CitationResponse>,
): number[] | null {
  const nums = inner
    .split(/[\s,;]+/)
    .map((part) => Number(part))
    .filter((n) => partIsValidInt(n));
  if (nums.length === 0) return null;
  if (!nums.every((n) => citationsByIndex.has(n))) return null;
  const unique: number[] = [];
  const seen = new Set<number>();
  for (const n of nums) {
    if (!seen.has(n)) {
      seen.add(n);
      unique.push(n);
    }
  }
  return unique;
}

function partIsValidInt(n: number): boolean {
  return Number.isInteger(n) && n > 0;
}

function extractInlinePieces(
  children: ReactNode,
  citationsByIndex: Map<number, CitationResponse>,
): InlinePiece[] {
  const pieces: InlinePiece[] = [];

  Children.forEach(children, (child) => {
    if (typeof child === 'string') {
      if (citationsByIndex.size === 0 || !child.includes('[')) {
        pieces.push({ kind: 'text', value: child });
        return;
      }

      CITATION_GROUP_RE.lastIndex = 0;
      let lastIndex = 0;
      let match: RegExpExecArray | null;
      while ((match = CITATION_GROUP_RE.exec(child)) !== null) {
        if (match.index > lastIndex) {
          pieces.push({
            kind: 'text',
            value: child.slice(lastIndex, match.index),
          });
        }
        const indices = parseGroupIndices(match[1], citationsByIndex);
        if (indices) {
          pieces.push({ kind: 'cite', indices, raw: match[0] });
        } else {
          pieces.push({ kind: 'text', value: match[0] });
        }
        lastIndex = match.index + match[0].length;
      }
      if (lastIndex < child.length) {
        pieces.push({ kind: 'text', value: child.slice(lastIndex) });
      }
      return;
    }

    if (isCodeElement(child)) {
      pieces.push({ kind: 'node', node: child });
      return;
    }

    pieces.push({ kind: 'node', node: child });
  });

  return pieces;
}

function collectNodeIndices(
  node: ReactNode,
  citationsByIndex: Map<number, CitationResponse>,
): number[] {
  const found: number[] = [];
  const seen = new Set<number>();

  const walk = (current: ReactNode) => {
    if (typeof current === 'string') {
      if (!current.includes('[')) return;
      CITATION_GROUP_RE.lastIndex = 0;
      let match: RegExpExecArray | null;
      while ((match = CITATION_GROUP_RE.exec(current)) !== null) {
        const indices = parseGroupIndices(match[1], citationsByIndex);
        if (indices) {
          for (const idx of indices) {
            if (!seen.has(idx)) {
              seen.add(idx);
              found.push(idx);
            }
          }
        }
      }
      return;
    }
    if (isCodeElement(current)) return;
    if (isValidElement<{ children?: ReactNode }>(current)) {
      Children.forEach(current.props.children, walk);
    }
  };

  walk(node);
  return found;
}

interface ClaimSegment {
  pieces: InlinePiece[];
  citationIndices: number[];
}

function splitPiecesIntoSentences(
  pieces: InlinePiece[],
  citationsByIndex: Map<number, CitationResponse>,
): ClaimSegment[] {
  const segments: ClaimSegment[] = [];
  let currentPieces: InlinePiece[] = [];
  let currentCites: number[] = [];
  const seenCites = new Set<number>();

  const addCite = (idx: number) => {
    if (!seenCites.has(idx)) {
      seenCites.add(idx);
      currentCites.push(idx);
    }
  };

  const flush = () => {
    if (currentPieces.length === 0) return;
    segments.push({ pieces: currentPieces, citationIndices: currentCites });
    currentPieces = [];
    currentCites = [];
    seenCites.clear();
  };

  for (let i = 0; i < pieces.length; i += 1) {
    const piece = pieces[i];
    if (piece.kind === 'cite') {
      currentPieces.push(piece);
      for (const idx of piece.indices) addCite(idx);
      continue;
    }
    if (piece.kind === 'node') {
      currentPieces.push(piece);
      for (const idx of collectNodeIndices(piece.node, citationsByIndex)) {
        addCite(idx);
      }
      continue;
    }

    // Text piece: split on sentence boundaries while keeping trailing punctuation attached
    const parts = piece.value.split(SENTENCE_BOUNDARY_RE);
    for (let j = 0; j < parts.length; j += 1) {
      const part = parts[j];
      if (!part) continue;
      currentPieces.push({ kind: 'text', value: part });

      const isBoundary = j % 2 === 1;
      if (isBoundary) {
        // Keep a trailing citation group immediately following the period attached to this sentence
        const nextPiece = pieces[i + 1];
        const endsPiece = j === parts.length - 1 || parts.slice(j + 1).every((p) => !p);
        if (endsPiece && nextPiece && nextPiece.kind === 'cite' && !/\s$/.test(part)) {
          continue;
        }
        flush();
      }
    }
  }
  flush();
  return segments;
}

function cleanTrailingSpaceBeforePunctuation(
  pieces: InlinePiece[],
  stripMarkers: boolean,
): InlinePiece[] {
  if (!stripMarkers) return pieces;

  const out = pieces.map((p) => (p.kind === 'text' ? { ...p } : p));
  for (let i = 0; i < out.length; i += 1) {
    if (out[i].kind !== 'cite') continue;
    // Find previous text piece and next non-cite text piece
    let prevTextIdx = i - 1;
    while (prevTextIdx >= 0 && out[prevTextIdx].kind === 'cite') {
      prevTextIdx -= 1;
    }
    let nextTextIdx = i + 1;
    while (nextTextIdx < out.length && out[nextTextIdx].kind === 'cite') {
      nextTextIdx += 1;
    }
    const prev = prevTextIdx >= 0 ? out[prevTextIdx] : null;
    const next = nextTextIdx < out.length ? out[nextTextIdx] : null;

    if (prev && prev.kind === 'text') {
      if (next && next.kind === 'text' && /^[.,;:!?)\]]/.test(next.value)) {
        prev.value = prev.value.replace(/[ \t]+$/, '');
      } else if (!next) {
        prev.value = prev.value.replace(/[ \t]+$/, '');
      } else if (next.kind === 'text' && /^[ \t]+/.test(next.value)) {
        prev.value = prev.value.replace(/[ \t]+$/, '');
      }
    }
  }
  return out;
}

interface MarkdownMessageProps {
  content: string;
  citations?: CitationResponse[];
  showMarkers?: boolean;
}

export function MarkdownMessage({
  content,
  citations = [],
  showMarkers = false,
}: MarkdownMessageProps) {
  const { selectedCitation, selectCitation } = useWorkspace();
  const [hoveredSegmentCites, setHoveredSegmentCites] = useState<number[]>([]);
  const [hoveredSourceIndex, setHoveredSourceIndex] = useState<number | null>(
    null,
  );

  const sortedCitations = useMemo(
    () =>
      [...citations].sort((a, b) => a.evidence_index - b.evidence_index),
    [citations],
  );

  const cleanedContent = useMemo(
    () => cleanParentheticalCitations(content, sortedCitations),
    [content, sortedCitations],
  );

  const citationsByIndex = useMemo(() => {
    const map = new Map<number, CitationResponse>();
    for (const c of sortedCitations) {
      if (!map.has(c.evidence_index)) {
        map.set(c.evidence_index, c);
      }
    }
    return map;
  }, [sortedCitations]);

  const renderInlinePieces = useCallback(
    (pieces: InlinePiece[], keyPrefix: string): ReactNode => {
      const normalized = cleanTrailingSpaceBeforePunctuation(
        pieces,
        !showMarkers,
      );

      return normalized.map((piece, idx) => {
        if (piece.kind === 'text') {
          return <Fragment key={`${keyPrefix}-t-${idx}`}>{piece.value}</Fragment>;
        }
        if (piece.kind === 'node') {
          return <Fragment key={`${keyPrefix}-n-${idx}`}>{piece.node}</Fragment>;
        }
        if (!showMarkers) {
          return null;
        }

        return (
          <span
            key={`${keyPrefix}-c-${idx}`}
            className="inline-flex items-baseline gap-0.5 ml-0.5"
          >
            {piece.indices.map((num) => {
              const matched = citationsByIndex.get(num);
              if (!matched) return null;
              const isActive = selectedCitation?.id === matched.id;
              const isHovered = hoveredSourceIndex === num;
              return (
                <button
                  key={`${keyPrefix}-c-${idx}-${num}`}
                  type="button"
                  onClick={() => selectCitation(matched)}
                  onMouseEnter={() => setHoveredSourceIndex(num)}
                  onMouseLeave={() => setHoveredSourceIndex(null)}
                  title={`${matched.document_title}${
                    matched.page_number !== null ? ` · p. ${matched.page_number}` : ''
                  }`}
                  aria-label={`Inspect citation ${num}: ${matched.document_title}`}
                  className={`inline-flex items-center rounded px-1 py-0 align-super font-mono text-[10px] font-medium leading-none transition-colors duration-150 ${
                    isActive || isHovered
                      ? 'bg-[var(--color-accent-soft)] text-[var(--color-accent)]'
                      : 'text-[var(--color-cyan)] hover:bg-[var(--color-accent-soft)] hover:text-[var(--color-accent)]'
                  }`}
                >
                  {toSuperscript(num)}
                </button>
              );
            })}
          </span>
        );
      });
    },
    [
      citationsByIndex,
      hoveredSourceIndex,
      selectCitation,
      selectedCitation?.id,
      showMarkers,
    ],
  );

  const renderSegmentList = useCallback(
    (children: ReactNode, splitSentences: boolean, prefix: string): ReactNode => {
      if (citationsByIndex.size === 0) {
        return children;
      }

      const pieces = extractInlinePieces(children, citationsByIndex);
      const segments: ClaimSegment[] = splitSentences
        ? splitPiecesIntoSentences(pieces, citationsByIndex)
        : [
            {
              pieces,
              citationIndices: (() => {
                const all: number[] = [];
                const seen = new Set<number>();
                for (const p of pieces) {
                  const list =
                    p.kind === 'cite'
                      ? p.indices
                      : p.kind === 'node'
                        ? collectNodeIndices(p.node, citationsByIndex)
                        : [];
                  for (const idx of list) {
                    if (!seen.has(idx)) {
                      seen.add(idx);
                      all.push(idx);
                    }
                  }
                }
                return all;
              })(),
            },
          ];

      return segments.map((seg, segIdx) => {
        const hasCites = seg.citationIndices.length > 0;
        const isSourceHovered =
          hoveredSourceIndex !== null &&
          seg.citationIndices.includes(hoveredSourceIndex);

        if (!hasCites) {
          return (
            <Fragment key={`${prefix}-seg-${segIdx}`}>
              {renderInlinePieces(seg.pieces, `${prefix}-${segIdx}`)}
            </Fragment>
          );
        }

        return (
          <span
            key={`${prefix}-seg-${segIdx}`}
            data-cited={seg.citationIndices.join(',')}
            onMouseEnter={() => setHoveredSegmentCites(seg.citationIndices)}
            onMouseLeave={() => setHoveredSegmentCites([])}
            style={{ boxDecorationBreak: 'clone', WebkitBoxDecorationBreak: 'clone' }}
            className={`rounded-[4px] px-0.5 -mx-0.5 transition-colors duration-150 ${
              isSourceHovered
                ? 'bg-[var(--color-citation-highlight)] text-[var(--color-ink-display)]'
                : 'hover:bg-[var(--color-citation-segment-hover)]'
            }`}
          >
            {renderInlinePieces(seg.pieces, `${prefix}-${segIdx}`)}
          </span>
        );
      });
    },
    [citationsByIndex, hoveredSourceIndex, renderInlinePieces],
  );

  // Strip valid inline markers cleanly inside inline emphasis wrappers (strong/em)
  const renderStrippedInline = useCallback(
    (children: ReactNode, prefix: string): ReactNode => {
      if (citationsByIndex.size === 0) return children;
      const pieces = extractInlinePieces(children, citationsByIndex);
      return renderInlinePieces(pieces, prefix);
    },
    [citationsByIndex, renderInlinePieces],
  );

  const components: Components = {
    h1: ({ children }) => (
      <h1 className="mt-4 mb-2 text-base font-medium tracking-tight text-[var(--color-ink-display)] first:mt-0">
        {renderSegmentList(children, false, 'h1')}
      </h1>
    ),
    h2: ({ children }) => (
      <h2 className="mt-3.5 mb-1.5 text-[15px] font-medium tracking-tight text-[var(--color-ink-display)] first:mt-0">
        {renderSegmentList(children, false, 'h2')}
      </h2>
    ),
    h3: ({ children }) => (
      <h3 className="mt-3 mb-1 text-sm font-medium text-[var(--color-ink-display)] first:mt-0">
        {renderSegmentList(children, false, 'h3')}
      </h3>
    ),
    p: ({ children }) => (
      <p className="mb-2.5 text-sm leading-relaxed text-[var(--color-ink-primary)] last:mb-0">
        {renderSegmentList(children, true, 'p')}
      </p>
    ),
    ul: ({ children }) => (
      <ul className="mb-2.5 list-disc space-y-1 pl-5 text-sm leading-relaxed text-[var(--color-ink-primary)] last:mb-0">
        {children}
      </ul>
    ),
    ol: ({ children }) => (
      <ol className="mb-2.5 list-decimal space-y-1 pl-5 text-sm leading-relaxed text-[var(--color-ink-primary)] last:mb-0">
        {children}
      </ol>
    ),
    li: ({ children }) => (
      <li className="leading-relaxed">
        {renderSegmentList(children, false, 'li')}
      </li>
    ),
    strong: ({ children }) => (
      <strong className="font-semibold text-[var(--color-ink-display)]">
        {renderStrippedInline(children, 'strong')}
      </strong>
    ),
    em: ({ children }) => (
      <em className="italic text-[var(--color-ink-display)]">
        {renderStrippedInline(children, 'em')}
      </em>
    ),
    blockquote: ({ children }) => (
      <blockquote className="my-2.5 border-l-2 border-[var(--color-accent)] pl-3 text-sm text-[var(--color-ink-secondary)]">
        {renderSegmentList(children, true, 'bq')}
      </blockquote>
    ),
    a: ({ href, children }) => (
      <a
        href={href}
        target="_blank"
        rel="noopener noreferrer"
        className="text-[var(--color-cyan)] underline decoration-[var(--color-border-strong)] underline-offset-2 hover:text-[var(--color-accent)] transition-colors duration-150"
      >
        {children}
      </a>
    ),
    pre: ({ children }) => (
      <pre className="my-2.5 overflow-x-auto rounded-[var(--control-radius)] border border-[var(--color-border)] bg-[var(--color-bg-canvas)] p-3 font-mono text-xs leading-relaxed text-[var(--color-ink-display)]">
        {children}
      </pre>
    ),
    code: ({
      className,
      children,
      ...rest
    }: ComponentPropsWithoutRef<'code'>) => {
      const isBlock = Boolean(className) || String(children).includes('\n');
      if (isBlock) {
        return (
          <code className={`font-mono text-xs ${className ?? ''}`} {...rest}>
            {children}
          </code>
        );
      }
      return (
        <code
          className="rounded-[4px] border border-[var(--color-border)] bg-[var(--color-bg-canvas)] px-1 py-0.5 font-mono text-xs text-[var(--color-cyan)]"
          {...rest}
        >
          {children}
        </code>
      );
    },
    table: ({ children }) => (
      <div className="my-3 overflow-x-auto rounded-[var(--control-radius)] border border-[var(--color-border)]">
        <table className="w-full border-collapse text-left text-xs">
          {children}
        </table>
      </div>
    ),
    thead: ({ children }) => (
      <thead className="border-b border-[var(--color-border)] bg-[var(--color-bg-canvas)]/90 font-mono text-[11px] uppercase tracking-wide text-[var(--color-ink-display)]">
        {children}
      </thead>
    ),
    tbody: ({ children }) => (
      <tbody className="divide-y divide-[var(--color-border)]">
        {children}
      </tbody>
    ),
    th: ({ children }) => (
      <th className="px-3 py-2 font-medium">
        {renderStrippedInline(children, 'th')}
      </th>
    ),
    td: ({ children }) => (
      <td className="px-3 py-2 text-[var(--color-ink-primary)]">
        {renderSegmentList(children, false, 'td')}
      </td>
    ),
    hr: () => <hr className="my-3 border-[var(--color-border)]" />,
  };

  return (
    <div className="space-y-3">
      <div className="min-w-0 break-words">
        <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>
          {cleanedContent}
        </ReactMarkdown>
      </div>

      {sortedCitations.length > 0 && (
        <div className="border-t border-[var(--color-border)] pt-2.5">
          <div className="mb-1.5 flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-[var(--color-ink-secondary)]">
            <BookOpen className="h-3 w-3 text-[var(--color-cyan)]" strokeWidth={1.5} />
            <span>Sources</span>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {sortedCitations.map((citation) => {
              const isActive = selectedCitation?.id === citation.id;
              const isLinkedHover = hoveredSegmentCites.includes(
                citation.evidence_index,
              );
              const highlighted = isActive || isLinkedHover;
              return (
                <button
                  key={citation.id}
                  type="button"
                  onClick={() => selectCitation(citation)}
                  onMouseEnter={() =>
                    setHoveredSourceIndex(citation.evidence_index)
                  }
                  onMouseLeave={() => setHoveredSourceIndex(null)}
                  className={`inline-flex max-w-full items-center gap-1.5 rounded-[var(--control-radius)] border px-2 py-1 text-left font-mono text-[11px] transition-colors duration-150 ${
                    highlighted
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent-soft)] text-[var(--color-accent)]'
                      : 'border-[var(--color-border)] bg-[var(--color-bg-canvas)]/70 text-[var(--color-ink-primary)] hover:border-[var(--color-border-strong)] hover:text-[var(--color-ink-display)]'
                  }`}
                >
                  <span
                    className={
                      highlighted
                        ? 'text-[var(--color-accent)] font-medium'
                        : 'text-[var(--color-cyan)] font-medium'
                    }
                  >
                    [{citation.evidence_index}]
                  </span>
                  <FileText className="h-3 w-3 shrink-0 opacity-75" strokeWidth={1.5} />
                  <span className="truncate max-w-[180px]">
                    {citation.document_title}
                  </span>
                  {citation.page_number !== null && (
                    <span className="shrink-0 text-[10px] text-[var(--color-ink-secondary)]">
                      p.{citation.page_number}
                    </span>
                  )}
                </button>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
