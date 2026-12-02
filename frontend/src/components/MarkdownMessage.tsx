import {
  Children,
  Fragment,
  useMemo,
  type ComponentPropsWithoutRef,
  type ReactNode,
} from 'react';
import ReactMarkdown, { type Components } from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { BookOpen, FileText } from 'lucide-react';
import { useWorkspace } from '../hooks/useWorkspace';
import type { CitationResponse } from '../types/api';

const CITATION_TOKEN_RE = /(\[\d+\])/g;
const CODE_SEGMENT_RE = /(```[\s\S]*?```|`[^`\n]+`)/g;
const PAREN_SEGMENT_RE = /\(([^()\n]+)\)/g;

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

interface MarkdownMessageProps {
  content: string;
  citations?: CitationResponse[];
}

export function MarkdownMessage({
  content,
  citations = [],
}: MarkdownMessageProps) {
  const { selectedCitation, selectCitation } = useWorkspace();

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

  const renderCitationText = (text: string): ReactNode => {
    if (citationsByIndex.size === 0 || !text.includes('[')) {
      return text;
    }

    const parts = text.split(CITATION_TOKEN_RE);
    if (parts.length === 1) {
      return text;
    }

    return parts.map((part, idx) => {
      if (part.startsWith('[') && part.endsWith(']')) {
        const num = Number(part.slice(1, -1));
        const matched = Number.isInteger(num) ? citationsByIndex.get(num) : undefined;
        if (matched) {
          const isActive = selectedCitation?.id === matched.id;
          return (
            <button
              key={`cite-${idx}-${num}`}
              type="button"
              onClick={() => selectCitation(matched)}
              title={`${matched.document_title}${
                matched.page_number !== null ? ` · p. ${matched.page_number}` : ''
              }`}
              aria-label={`Inspect citation ${num}: ${matched.document_title}`}
              className={`mx-0.5 inline-flex items-center rounded-[2px] border px-1.5 py-0.5 align-baseline font-mono text-[11px] font-medium leading-none transition-colors duration-150 ${
                isActive
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent-soft)] text-[var(--color-accent)]'
                  : 'border-[var(--color-border-strong)] bg-[var(--color-bg-canvas)] text-[var(--color-cyan)] hover:border-[var(--color-accent)] hover:text-[var(--color-accent)]'
              }`}
            >
              [{num}]
            </button>
          );
        }
      }
      return <Fragment key={`txt-${idx}`}>{part}</Fragment>;
    });
  };

  const mapChildren = (children: ReactNode): ReactNode =>
    Children.map(children, (child) =>
      typeof child === 'string' ? renderCitationText(child) : child,
    );

  const components: Components = {
    h1: ({ children }) => (
      <h1 className="mt-4 mb-2 text-base font-medium tracking-tight text-[var(--color-ink-display)] first:mt-0">
        {mapChildren(children)}
      </h1>
    ),
    h2: ({ children }) => (
      <h2 className="mt-3.5 mb-1.5 text-[15px] font-medium tracking-tight text-[var(--color-ink-display)] first:mt-0">
        {mapChildren(children)}
      </h2>
    ),
    h3: ({ children }) => (
      <h3 className="mt-3 mb-1 text-sm font-medium text-[var(--color-ink-display)] first:mt-0">
        {mapChildren(children)}
      </h3>
    ),
    p: ({ children }) => (
      <p className="mb-2.5 text-sm leading-relaxed text-[var(--color-ink-primary)] last:mb-0">
        {mapChildren(children)}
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
      <li className="leading-relaxed">{mapChildren(children)}</li>
    ),
    strong: ({ children }) => (
      <strong className="font-semibold text-[var(--color-ink-display)]">
        {mapChildren(children)}
      </strong>
    ),
    em: ({ children }) => (
      <em className="italic text-[var(--color-ink-display)]">
        {mapChildren(children)}
      </em>
    ),
    blockquote: ({ children }) => (
      <blockquote className="my-2.5 border-l-2 border-[var(--color-accent)] pl-3 text-sm text-[var(--color-ink-secondary)]">
        {mapChildren(children)}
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
          className="rounded-[2px] border border-[var(--color-border)] bg-[var(--color-bg-canvas)] px-1 py-0.5 font-mono text-xs text-[var(--color-cyan)]"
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
      <th className="px-3 py-2 font-medium">{mapChildren(children)}</th>
    ),
    td: ({ children }) => (
      <td className="px-3 py-2 text-[var(--color-ink-primary)]">
        {mapChildren(children)}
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
              return (
                <button
                  key={citation.id}
                  type="button"
                  onClick={() => selectCitation(citation)}
                  className={`inline-flex max-w-full items-center gap-1.5 rounded-[var(--control-radius)] border px-2 py-1 text-left font-mono text-[11px] transition-colors duration-150 ${
                    isActive
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent-soft)] text-[var(--color-accent)]'
                      : 'border-[var(--color-border)] bg-[var(--color-bg-canvas)]/70 text-[var(--color-ink-primary)] hover:border-[var(--color-border-strong)] hover:text-[var(--color-ink-display)]'
                  }`}
                >
                  <span
                    className={
                      isActive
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
