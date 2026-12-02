import '../lib/pdfWorker';
import {
  Fragment,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type FormEvent,
} from 'react';
import { Document, Page } from 'react-pdf';
import 'react-pdf/dist/Page/AnnotationLayer.css';
import 'react-pdf/dist/Page/TextLayer.css';
import {
  AlertCircle,
  ChevronLeft,
  ChevronRight,
  FileSearch,
  FileText,
  Loader2,
  Maximize2,
  Presentation,
  Table as TableIcon,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { useWorkspace } from '../hooks/useWorkspace';
import { api, ApiError } from '../lib/api';
import {
  buildHighlightRegex,
  extractNormalizedBBoxes,
  getDocumentFormat,
  highlightPdfTextItem,
  parseContentBlocks,
  type ContentBlock,
} from '../lib/evidenceUtils';
import type { DocumentChunkResponse } from '../types/api';

const MIN_SCALE = 0.5;
const MAX_SCALE = 2.5;
const SCALE_STEP = 0.15;

interface LoadedPdfState {
  docId: string;
  url: string | null;
  error: string | null;
  nonPdf: boolean;
  numPages: number;
}

function isAbortError(err: unknown): boolean {
  return err instanceof DOMException && err.name === 'AbortError';
}

function isPdfFilename(title: string): boolean {
  const lower = title.trim().toLowerCase();
  if (!lower.includes('.')) return true;
  return lower.endsWith('.pdf');
}

function HighlightedText({
  text,
  regex,
}: {
  text: string;
  regex: RegExp | null;
}) {
  if (!regex || !text) {
    return <>{text}</>;
  }

  const localRegex = new RegExp(regex.source, regex.flags);
  const nodes: Array<{ key: string; value: string; highlighted: boolean }> = [];
  let lastIdx = 0;
  let counter = 0;

  for (const match of text.matchAll(localRegex)) {
    const start = match.index ?? 0;
    const matched = match[0];
    if (!matched) continue;
    if (start > lastIdx) {
      nodes.push({
        key: `t-${counter++}`,
        value: text.slice(lastIdx, start),
        highlighted: false,
      });
    }
    nodes.push({
      key: `h-${counter++}`,
      value: matched,
      highlighted: true,
    });
    lastIdx = start + matched.length;
  }

  if (nodes.length === 0) {
    return <>{text}</>;
  }
  if (lastIdx < text.length) {
    nodes.push({
      key: 't-end',
      value: text.slice(lastIdx),
      highlighted: false,
    });
  }

  return (
    <>
      {nodes.map((node) =>
        node.highlighted ? (
          <mark
            key={node.key}
            className="rounded-[2px] bg-[var(--color-accent-soft)] px-0.5 text-[var(--color-ink-display)] ring-1 ring-[var(--color-accent-border)]"
          >
            {node.value}
          </mark>
        ) : (
          <Fragment key={node.key}>{node.value}</Fragment>
        ),
      )}
    </>
  );
}

function ExtractedTable({
  headers,
  rows,
}: {
  headers: string[];
  rows: string[][];
}) {
  return (
    <div className="overflow-x-auto rounded-[var(--control-radius)] border border-[var(--color-border)] bg-[var(--color-bg-canvas)]/90">
      <table className="w-full border-collapse text-left text-xs">
        <thead className="border-b border-[var(--color-border)] bg-[var(--color-bg-surface)] font-mono text-[10px] uppercase tracking-wider text-[var(--color-ink-display)]">
          <tr>
            {headers.map((header, idx) => (
              <th key={idx} className="px-2.5 py-1.5 font-medium whitespace-nowrap">
                {header || `Col ${idx + 1}`}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y divide-[var(--color-border)]">
          {rows.map((row, rIdx) => (
            <tr
              key={rIdx}
              className="hover:bg-[var(--color-bg-elevated)]/55 transition-colors duration-150"
            >
              {row.map((cell, cIdx) => (
                <td
                  key={cIdx}
                  className="px-2.5 py-1.5 font-mono text-[11px] text-[var(--color-ink-primary)] whitespace-nowrap"
                >
                  {cell || '—'}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ChunkBlocks({
  content,
  highlightRegex,
}: {
  content: string;
  highlightRegex: RegExp | null;
}) {
  const blocks: ContentBlock[] = useMemo(
    () => parseContentBlocks(content),
    [content],
  );

  return (
    <div className="space-y-2.5">
      {blocks.map((block, idx) =>
        block.kind === 'table' ? (
          <ExtractedTable
            key={`tbl-${idx}`}
            headers={block.headers}
            rows={block.rows}
          />
        ) : (
          <p
            key={`txt-${idx}`}
            className="text-xs leading-relaxed text-[var(--color-ink-primary)] whitespace-pre-wrap break-words"
          >
            <HighlightedText text={block.text} regex={highlightRegex} />
          </p>
        ),
      )}
    </div>
  );
}

export function EvidenceViewer() {
  const {
    activeWorkspaceId,
    selectedCitation,
    selectCitation,
    toggleEvidence,
  } = useWorkspace();

  const citationDocId = selectedCitation?.document_id ?? null;
  const citationKey = selectedCitation
    ? `${selectedCitation.id}:${selectedCitation.page_number ?? 1}`
    : null;
  const isLikelyPdf = selectedCitation
    ? isPdfFilename(selectedCitation.document_title)
    : false;

  const [loadedPdf, setLoadedPdf] = useState<LoadedPdfState | null>(null);
  const [chunksByDocId, setChunksByDocId] = useState<
    Record<string, DocumentChunkResponse[]>
  >({});
  const [chunkErrors, setChunkErrors] = useState<Record<string, string>>({});

  const [manualPage, setManualPage] = useState<{
    key: string;
    page: number;
  } | null>(null);
  const [editingPageInput, setEditingPageInput] = useState<string | null>(null);
  const [zoomMode, setZoomMode] = useState<'fit' | 'custom'>('fit');
  const [scale, setScale] = useState<number>(1.0);
  const [containerWidth, setContainerWidth] = useState<number>(320);

  const viewportRef = useRef<HTMLDivElement | null>(null);
  const citedChunkRef = useRef<HTMLDivElement | null>(null);

  // Measure available PDF viewport width cleanly for "Fit" zoom mode
  useEffect(() => {
    const el = viewportRef.current;
    if (!el) return;

    const updateWidth = (next: number) => {
      if (next > 0) {
        setContainerWidth(Math.floor(next));
      }
    };

    updateWidth(el.clientWidth);
    const observer = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (entry) {
        updateWidth(entry.contentRect.width);
      }
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  // Fetch authenticated PDF blob whenever citationDocId changes
  useEffect(() => {
    if (!activeWorkspaceId || !citationDocId || !isLikelyPdf) {
      return;
    }

    const controller = new AbortController();
    let createdUrl: string | null = null;

    api.documents
      .getFileBlob(activeWorkspaceId, citationDocId, controller.signal)
      .then((blob) => {
        if (controller.signal.aborted) return;

        if (blob.type && !blob.type.toLowerCase().includes('pdf')) {
          setLoadedPdf({
            docId: citationDocId,
            url: null,
            error: null,
            nonPdf: true,
            numPages: 0,
          });
          return;
        }

        createdUrl = URL.createObjectURL(blob);
        setLoadedPdf({
          docId: citationDocId,
          url: createdUrl,
          error: null,
          nonPdf: false,
          numPages: 0,
        });
      })
      .catch((err: unknown) => {
        if (isAbortError(err) || controller.signal.aborted) {
          return;
        }
        setLoadedPdf({
          docId: citationDocId,
          url: null,
          error:
            err instanceof ApiError
              ? err.message
              : 'Unable to load source PDF document.',
          nonPdf: false,
          numPages: 0,
        });
      });

    return () => {
      controller.abort();
      if (createdUrl) {
        URL.revokeObjectURL(createdUrl);
      }
    };
  }, [activeWorkspaceId, citationDocId, isLikelyPdf]);

  // Fetch and cache document chunks per document_id
  const hasCachedChunks = Boolean(citationDocId && citationDocId in chunksByDocId);
  useEffect(() => {
    if (!activeWorkspaceId || !citationDocId || hasCachedChunks) {
      return;
    }

    const controller = new AbortController();
    api.documents
      .listChunks(activeWorkspaceId, citationDocId, controller.signal)
      .then((chunks) => {
        if (controller.signal.aborted) return;
        setChunksByDocId((prev) => ({ ...prev, [citationDocId]: chunks }));
      })
      .catch((err: unknown) => {
        if (isAbortError(err) || controller.signal.aborted) return;
        setChunkErrors((prev) => ({
          ...prev,
          [citationDocId]:
            err instanceof ApiError
              ? err.message
              : 'Unable to load document passages.',
        }));
      });

    return () => {
      controller.abort();
    };
  }, [activeWorkspaceId, citationDocId, hasCachedChunks]);

  const docChunks = useMemo(
    () => (citationDocId ? (chunksByDocId[citationDocId] ?? []) : []),
    [citationDocId, chunksByDocId],
  );

  const matchedChunk = useMemo(() => {
    if (!selectedCitation || docChunks.length === 0) return null;
    if (selectedCitation.chunk_id) {
      const byId = docChunks.find((c) => c.id === selectedCitation.chunk_id);
      if (byId) return byId;
    }
    const snippet = selectedCitation.quote.trim().slice(0, 48).toLowerCase();
    return (
      docChunks.find(
        (c) =>
          (selectedCitation.page_number === null ||
            c.page_number === selectedCitation.page_number) &&
          snippet.length > 0 &&
          c.content.toLowerCase().includes(snippet),
      ) ?? null
    );
  }, [selectedCitation, docChunks]);

  const docFormat = useMemo(() => {
    if (!selectedCitation) return 'pdf';
    if (loadedPdf?.docId === citationDocId && loadedPdf.nonPdf) {
      const fmt = getDocumentFormat(selectedCitation.document_title, docChunks);
      return fmt === 'pdf' ? 'text' : fmt;
    }
    return getDocumentFormat(selectedCitation.document_title, docChunks);
  }, [selectedCitation, loadedPdf, citationDocId, docChunks]);

  const isNonPdf = Boolean(
    selectedCitation &&
      (docFormat !== 'pdf' ||
        (loadedPdf?.docId === citationDocId && loadedPdf.nonPdf)),
  );

  const pptxSlides = useMemo(() => {
    if (docFormat !== 'pptx' || docChunks.length === 0) return [];
    const grouped = new Map<
      number,
      { slideNumber: number; title: string | null; chunks: DocumentChunkResponse[] }
    >();
    for (const chunk of docChunks) {
      const slideNum = chunk.page_number ?? 1;
      const existing = grouped.get(slideNum);
      if (existing) {
        existing.chunks.push(chunk);
        if (!existing.title && chunk.section_heading) {
          existing.title = chunk.section_heading;
        }
      } else {
        grouped.set(slideNum, {
          slideNumber: slideNum,
          title: chunk.section_heading,
          chunks: [chunk],
        });
      }
    }
    return [...grouped.values()].sort((a, b) => a.slideNumber - b.slideNumber);
  }, [docFormat, docChunks]);

  const activeDocState =
    loadedPdf && loadedPdf.docId === citationDocId ? loadedPdf : null;
  const pdfNumPages = activeDocState?.numPages ?? 0;

  const totalPages =
    docFormat === 'pptx' ? pptxSlides.length : pdfNumPages;

  const currentPage = useMemo(() => {
    const requested =
      manualPage && citationKey && manualPage.key === citationKey
        ? manualPage.page
        : (selectedCitation?.page_number ?? 1);
    const floorClamped = Math.max(1, Math.floor(requested) || 1);
    return totalPages > 0 ? Math.min(floorClamped, totalPages) : floorClamped;
  }, [manualPage, citationKey, selectedCitation?.page_number, totalPages]);

  const activeSlide = useMemo(() => {
    if (docFormat !== 'pptx' || pptxSlides.length === 0) return null;
    return (
      pptxSlides.find((s) => s.slideNumber === currentPage) ??
      pptxSlides[Math.min(currentPage - 1, pptxSlides.length - 1)] ??
      pptxSlides[0]
    );
  }, [docFormat, pptxSlides, currentPage]);

  // Auto-scroll to cited chunk in DOCX/TXT/MD reader
  useEffect(() => {
    if (docFormat === 'docx' || docFormat === 'text') {
      citedChunkRef.current?.scrollIntoView({
        behavior: 'smooth',
        block: 'center',
      });
    }
  }, [docFormat, matchedChunk?.id, docChunks.length]);

  const highlightRegex = useMemo(
    () =>
      selectedCitation ? buildHighlightRegex(selectedCitation.quote) : null,
    [selectedCitation],
  );

  const isCitedPdfPage =
    selectedCitation?.page_number === null ||
    selectedCitation?.page_number === currentPage;

  const pdfBBoxes = useMemo(
    () =>
      isCitedPdfPage
        ? extractNormalizedBBoxes(matchedChunk, currentPage)
        : [],
    [isCitedPdfPage, matchedChunk, currentPage],
  );

  const customTextRenderer = useCallback(
    ({ str }: { str: string }) => {
      if (!isCitedPdfPage) return str;
      return highlightPdfTextItem(str, highlightRegex);
    },
    [isCitedPdfPage, highlightRegex],
  );

  const pdfPageTables = useMemo(() => {
    if (docFormat !== 'pdf' || docChunks.length === 0) return [];
    const pageChunks = docChunks.filter(
      (c) =>
        c.page_number === currentPage ||
        (matchedChunk && c.id === matchedChunk.id),
    );
    const tables: Array<{ headers: string[]; rows: string[][] }> = [];
    for (const chunk of pageChunks) {
      for (const block of parseContentBlocks(chunk.content)) {
        if (block.kind === 'table') {
          tables.push({ headers: block.headers, rows: block.rows });
        }
      }
    }
    return tables;
  }, [docFormat, docChunks, currentPage, matchedChunk]);

  const isLoadingBlob = Boolean(
    activeWorkspaceId &&
      citationDocId &&
      !isNonPdf &&
      (!activeDocState ||
        (activeDocState.url === null &&
          !activeDocState.error &&
          !activeDocState.nonPdf)),
  );
  const isLoadingChunks = Boolean(
    activeWorkspaceId &&
      citationDocId &&
      !hasCachedChunks &&
      !(citationDocId in chunkErrors),
  );

  const goToPage = (nextPage: number) => {
    if (!citationKey) return;
    const bounded =
      totalPages > 0
        ? Math.min(Math.max(1, nextPage), totalPages)
        : Math.max(1, nextPage);
    setManualPage({ key: citationKey, page: bounded });
    setEditingPageInput(null);
  };

  const handlePageSubmit = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (editingPageInput === null) return;
    const parsed = Number.parseInt(editingPageInput, 10);
    if (Number.isFinite(parsed)) {
      goToPage(parsed);
    } else {
      setEditingPageInput(null);
    }
  };

  const handleZoomOut = () => {
    const base = zoomMode === 'fit' ? 1.0 : scale;
    setZoomMode('custom');
    setScale(Math.max(MIN_SCALE, Number((base - SCALE_STEP).toFixed(2))));
  };

  const handleZoomIn = () => {
    const base = zoomMode === 'fit' ? 1.0 : scale;
    setZoomMode('custom');
    setScale(Math.min(MAX_SCALE, Number((base + SCALE_STEP).toFixed(2))));
  };

  const handleZoomReset = () => {
    setZoomMode('custom');
    setScale(1.0);
  };

  const fitWidth = Math.max(220, containerWidth - 28);

  return (
    <div className="flex flex-1 flex-col min-h-0 overflow-hidden">
      {/* Right Pane Header */}
      <div className="h-10 px-4 border-b border-[var(--color-border)] flex items-center justify-between gap-2 shrink-0">
        <div className="flex items-center gap-2 min-w-0">
          <FileSearch
            className="h-3.5 w-3.5 text-[var(--color-cyan)] shrink-0"
            strokeWidth={1.5}
          />
          <h2 className="text-xs font-medium tracking-wide uppercase text-[var(--color-ink-display)]">
            Evidence
          </h2>
          {selectedCitation && (
            <span className="rounded-[2px] border border-[var(--color-accent-border)] bg-[var(--color-accent-soft)] px-1.5 py-0.5 font-mono text-[10px] font-medium text-[var(--color-accent)]">
              [{selectedCitation.evidence_index}]
            </span>
          )}
        </div>

        <div className="flex items-center gap-1 shrink-0">
          {selectedCitation && (
            <button
              type="button"
              onClick={() => selectCitation(null)}
              className="px-2 py-0.5 rounded-[2px] border border-[var(--color-border)] font-mono text-[10px] text-[var(--color-ink-secondary)] hover:text-[var(--color-ink-display)] hover:border-[var(--color-border-strong)] transition-colors duration-150"
            >
              Clear
            </button>
          )}
          <button
            type="button"
            onClick={toggleEvidence}
            aria-label="Collapse evidence viewer"
            className="hidden lg:inline-flex p-1 rounded-[2px] text-[var(--color-ink-secondary)] hover:text-[var(--color-ink-display)] transition-colors duration-150"
          >
            <X className="h-3.5 w-3.5" strokeWidth={1.5} />
          </button>
        </div>
      </div>

      {!selectedCitation ? (
        <div className="flex-1 overflow-y-auto p-4">
          <div className="rounded-[var(--panel-radius)] border border-[var(--color-border)] bg-[var(--color-bg-canvas)]/70 p-4 space-y-2">
            <p className="font-mono text-[11px] text-[var(--color-cyan)]">
              Evidence Viewer Ready
            </p>
            <p className="text-xs leading-relaxed text-[var(--color-ink-secondary)]">
              Click any verified{' '}
              <code className="font-mono text-[var(--color-cyan)]">[N]</code>{' '}
              citation in an assistant answer to open the cited PDF page, slide,
              or document passage with highlighted evidence.
            </p>
          </div>
        </div>
      ) : (
        <div className="flex-1 flex flex-col min-h-0 overflow-hidden">
          {/* Pinned Verified Citation Metadata + Excerpt */}
          <div className="border-b border-[var(--color-border)] bg-[var(--color-bg-canvas)]/75 px-3.5 py-3 space-y-2 shrink-0">
            <div className="flex items-center justify-between gap-2 min-w-0">
              <div className="flex items-center gap-1.5 min-w-0">
                {docFormat === 'pptx' ? (
                  <Presentation
                    className="h-3.5 w-3.5 shrink-0 text-[var(--color-cyan)]"
                    strokeWidth={1.5}
                  />
                ) : (
                  <FileText
                    className="h-3.5 w-3.5 shrink-0 text-[var(--color-cyan)]"
                    strokeWidth={1.5}
                  />
                )}
                <h3
                  title={selectedCitation.document_title}
                  className="truncate text-xs font-medium text-[var(--color-ink-display)]"
                >
                  {selectedCitation.document_title}
                </h3>
              </div>
              {selectedCitation.page_number !== null && (
                <button
                  type="button"
                  onClick={() => goToPage(selectedCitation.page_number ?? 1)}
                  title={
                    docFormat === 'pptx'
                      ? 'Jump to cited slide'
                      : 'Jump to cited page'
                  }
                  className="shrink-0 rounded-[2px] border border-[var(--color-border-strong)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--color-cyan)] hover:border-[var(--color-accent)] hover:text-[var(--color-accent)] transition-colors duration-150"
                >
                  {docFormat === 'pptx'
                    ? `Slide ${selectedCitation.page_number}`
                    : `Cited p.${selectedCitation.page_number}`}
                </button>
              )}
            </div>

            <blockquote className="max-h-24 overflow-y-auto rounded-[var(--control-radius)] border border-[var(--color-border)] bg-[var(--color-bg-surface)] px-2.5 py-2 text-[11px] leading-relaxed text-[var(--color-ink-primary)] whitespace-pre-wrap">
              {selectedCitation.quote}
            </blockquote>
          </div>

          {/* Compact PDF Toolbar */}
          {!isNonPdf && (
            <div className="h-9 px-3 border-b border-[var(--color-border)] surface-paper flex items-center justify-between gap-2 shrink-0">
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => goToPage(currentPage - 1)}
                  disabled={currentPage <= 1 || isLoadingBlob}
                  aria-label="Previous page"
                  className="p-1 rounded-[2px] border border-[var(--color-border)] text-[var(--color-ink-primary)] hover:border-[var(--color-border-strong)] disabled:opacity-40 transition-colors duration-150"
                >
                  <ChevronLeft className="h-3.5 w-3.5" strokeWidth={1.5} />
                </button>

                <form
                  onSubmit={handlePageSubmit}
                  className="flex items-center gap-1 font-mono text-[11px] text-[var(--color-ink-secondary)]"
                >
                  <input
                    type="text"
                    inputMode="numeric"
                    aria-label="Page number"
                    disabled={pdfNumPages === 0}
                    value={
                      editingPageInput !== null
                        ? editingPageInput
                        : String(currentPage)
                    }
                    onFocus={(e) => {
                      setEditingPageInput(String(currentPage));
                      e.currentTarget.select();
                    }}
                    onChange={(e) => setEditingPageInput(e.target.value)}
                    onBlur={() => {
                      if (editingPageInput !== null) {
                        const parsed = Number.parseInt(editingPageInput, 10);
                        if (Number.isFinite(parsed)) {
                          goToPage(parsed);
                        } else {
                          setEditingPageInput(null);
                        }
                      }
                    }}
                    className="w-9 rounded-[2px] border border-[var(--color-border)] bg-[var(--color-bg-canvas)] px-1 py-0.5 text-center text-[11px] text-[var(--color-ink-display)] focus:outline-none focus:border-[var(--color-accent)] disabled:opacity-50"
                  />
                  <span>/ {pdfNumPages > 0 ? pdfNumPages : '—'}</span>
                </form>

                <button
                  type="button"
                  onClick={() => goToPage(currentPage + 1)}
                  disabled={
                    pdfNumPages === 0 ||
                    currentPage >= pdfNumPages ||
                    isLoadingBlob
                  }
                  aria-label="Next page"
                  className="p-1 rounded-[2px] border border-[var(--color-border)] text-[var(--color-ink-primary)] hover:border-[var(--color-border-strong)] disabled:opacity-40 transition-colors duration-150"
                >
                  <ChevronRight className="h-3.5 w-3.5" strokeWidth={1.5} />
                </button>
              </div>

              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={handleZoomOut}
                  disabled={
                    isLoadingBlob ||
                    (zoomMode === 'custom' && scale <= MIN_SCALE)
                  }
                  aria-label="Zoom out"
                  className="p-1 rounded-[2px] border border-[var(--color-border)] text-[var(--color-ink-primary)] hover:border-[var(--color-border-strong)] disabled:opacity-40 transition-colors duration-150"
                >
                  <ZoomOut className="h-3.5 w-3.5" strokeWidth={1.5} />
                </button>

                <button
                  type="button"
                  onClick={handleZoomReset}
                  title="Reset zoom to 100%"
                  className="px-1.5 py-0.5 rounded-[2px] border border-[var(--color-border)] font-mono text-[10px] text-[var(--color-ink-display)] hover:border-[var(--color-border-strong)] transition-colors duration-150"
                >
                  {zoomMode === 'fit' ? 'Fit' : `${Math.round(scale * 100)}%`}
                </button>

                <button
                  type="button"
                  onClick={handleZoomIn}
                  disabled={
                    isLoadingBlob ||
                    (zoomMode === 'custom' && scale >= MAX_SCALE)
                  }
                  aria-label="Zoom in"
                  className="p-1 rounded-[2px] border border-[var(--color-border)] text-[var(--color-ink-primary)] hover:border-[var(--color-border-strong)] disabled:opacity-40 transition-colors duration-150"
                >
                  <ZoomIn className="h-3.5 w-3.5" strokeWidth={1.5} />
                </button>

                <button
                  type="button"
                  onClick={() => setZoomMode('fit')}
                  aria-pressed={zoomMode === 'fit'}
                  title="Fit page width"
                  aria-label="Fit page width"
                  className={`p-1 rounded-[2px] border transition-colors duration-150 ${
                    zoomMode === 'fit'
                      ? 'border-[var(--color-border-strong)] bg-[var(--color-bg-subtle)] text-[var(--color-cyan)]'
                      : 'border-[var(--color-border)] text-[var(--color-ink-secondary)] hover:text-[var(--color-ink-display)]'
                  }`}
                >
                  <Maximize2 className="h-3 w-3" strokeWidth={1.5} />
                </button>
              </div>
            </div>
          )}

          {/* PPTX Slide Navigation Toolbar */}
          {isNonPdf && docFormat === 'pptx' && pptxSlides.length > 0 && (
            <div className="h-9 px-3 border-b border-[var(--color-border)] surface-paper flex items-center justify-between gap-2 shrink-0">
              <span className="font-mono text-[11px] text-[var(--color-cyan)]">
                Slide {activeSlide?.slideNumber ?? currentPage} of{' '}
                {pptxSlides.length}
              </span>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => goToPage(currentPage - 1)}
                  disabled={currentPage <= 1}
                  className="inline-flex items-center gap-1 rounded-[2px] border border-[var(--color-border)] px-2 py-0.5 font-mono text-[10px] text-[var(--color-ink-primary)] hover:border-[var(--color-border-strong)] disabled:opacity-40"
                >
                  <ChevronLeft className="h-3 w-3" strokeWidth={1.5} />
                  <span>Prev Slide</span>
                </button>
                <button
                  type="button"
                  onClick={() => goToPage(currentPage + 1)}
                  disabled={currentPage >= pptxSlides.length}
                  className="inline-flex items-center gap-1 rounded-[2px] border border-[var(--color-border)] px-2 py-0.5 font-mono text-[10px] text-[var(--color-ink-primary)] hover:border-[var(--color-border-strong)] disabled:opacity-40"
                >
                  <span>Next Slide</span>
                  <ChevronRight className="h-3 w-3" strokeWidth={1.5} />
                </button>
              </div>
            </div>
          )}

          {/* Scrollable Evidence Content Viewport */}
          <div
            ref={viewportRef}
            className="flex-1 overflow-auto surface-concrete p-3.5"
          >
            {isNonPdf ? (
              isLoadingChunks ? (
                <div className="py-12 flex items-center justify-center gap-2 font-mono text-xs text-[var(--color-cyan)]">
                  <Loader2
                    className="h-4 w-4 animate-spin text-[var(--color-accent)]"
                    strokeWidth={1.75}
                  />
                  <span>Loading source passages...</span>
                </div>
              ) : citationDocId && chunkErrors[citationDocId] ? (
                <div
                  role="alert"
                  className="rounded-[var(--panel-radius)] border border-[var(--color-accent-border)] bg-[var(--color-accent-soft)] p-3.5 flex items-start gap-2 text-xs text-[var(--color-accent)]"
                >
                  <AlertCircle className="h-4 w-4 mt-0.5 shrink-0" />
                  <span>{chunkErrors[citationDocId]}</span>
                </div>
              ) : docFormat === 'pptx' && activeSlide ? (
                <div className="rounded-[var(--panel-radius)] border border-[var(--color-border-strong)] surface-paper p-4 space-y-3">
                  <div className="flex items-center justify-between gap-2 border-b border-[var(--color-border)] pb-2">
                    <span className="font-mono text-[11px] uppercase tracking-wider text-[var(--color-accent)]">
                      Slide {activeSlide.slideNumber}
                    </span>
                    {activeSlide.title && (
                      <span className="truncate text-xs font-medium text-[var(--color-ink-display)]">
                        {activeSlide.title}
                      </span>
                    )}
                  </div>
                  <div className="space-y-3">
                    {activeSlide.chunks.map((chunk) => {
                      const isCited = matchedChunk?.id === chunk.id;
                      return (
                        <div
                          key={chunk.id}
                          className={`rounded-[var(--control-radius)] border p-2.5 ${
                            isCited
                              ? 'border-[var(--color-accent-border)] bg-[var(--color-bg-canvas)]/90'
                              : 'border-[var(--color-border)] bg-[var(--color-bg-canvas)]/55'
                          }`}
                        >
                          <ChunkBlocks
                            content={chunk.content}
                            highlightRegex={isCited ? highlightRegex : null}
                          />
                        </div>
                      );
                    })}
                  </div>
                </div>
              ) : docChunks.length > 0 ? (
                <div className="space-y-2.5">
                  {docChunks.map((chunk) => {
                    const isCited = matchedChunk?.id === chunk.id;
                    return (
                      <div
                        key={chunk.id}
                        ref={isCited ? citedChunkRef : undefined}
                        className={`rounded-[var(--panel-radius)] border p-3.5 space-y-2 ${
                          isCited
                            ? 'border-l-2 border-l-[var(--color-accent)] border-[var(--color-accent-border)] surface-paper'
                            : 'border-[var(--color-border)] surface-paper/75'
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="truncate font-mono text-[10px] text-[var(--color-cyan)]">
                            {chunk.section_heading ||
                              `Passage ${chunk.chunk_index + 1}`}
                          </span>
                          {isCited && (
                            <span className="shrink-0 rounded-[2px] border border-[var(--color-accent-border)] bg-[var(--color-accent-soft)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--color-accent)]">
                              Cited
                            </span>
                          )}
                        </div>
                        <ChunkBlocks
                          content={chunk.content}
                          highlightRegex={isCited ? highlightRegex : null}
                        />
                      </div>
                    );
                  })}
                </div>
              ) : (
                <div className="rounded-[var(--panel-radius)] border border-[var(--color-border)] surface-paper p-4 text-xs text-[var(--color-ink-secondary)]">
                  No extracted text chunks available for this document; the
                  verified excerpt remains visible above.
                </div>
              )
            ) : isLoadingBlob ? (
              <div className="py-12 flex items-center justify-center gap-2 font-mono text-xs text-[var(--color-cyan)]">
                <Loader2
                  className="h-4 w-4 animate-spin text-[var(--color-accent)]"
                  strokeWidth={1.75}
                />
                <span>Loading PDF page...</span>
              </div>
            ) : activeDocState?.error ? (
              <div
                role="alert"
                className="w-full rounded-[var(--panel-radius)] border border-[var(--color-accent-border)] bg-[var(--color-accent-soft)] p-3.5 flex items-start gap-2 text-xs text-[var(--color-accent)]"
              >
                <AlertCircle
                  className="h-4 w-4 mt-0.5 shrink-0"
                  strokeWidth={1.75}
                />
                <span>{activeDocState.error}</span>
              </div>
            ) : activeDocState?.url ? (
              <div className="flex flex-col items-center gap-4">
                <Document
                  file={activeDocState.url}
                  onLoadSuccess={({ numPages: nextTotal }) => {
                    setLoadedPdf((prev) =>
                      prev && prev.docId === citationDocId
                        ? { ...prev, numPages: nextTotal, error: null }
                        : prev,
                    );
                  }}
                  onLoadError={(err) => {
                    setLoadedPdf((prev) =>
                      prev && prev.docId === citationDocId
                        ? {
                            ...prev,
                            error:
                              err instanceof Error
                                ? err.message
                                : 'Unable to parse PDF file.',
                          }
                        : prev,
                    );
                  }}
                  loading={
                    <div className="py-12 flex items-center gap-2 font-mono text-xs text-[var(--color-cyan)]">
                      <Loader2
                        className="h-4 w-4 animate-spin text-[var(--color-accent)]"
                        strokeWidth={1.75}
                      />
                      <span>Rendering PDF document...</span>
                    </div>
                  }
                  error={
                    <div
                      role="alert"
                      className="w-full rounded-[var(--panel-radius)] border border-[var(--color-accent-border)] bg-[var(--color-accent-soft)] p-3.5 text-xs text-[var(--color-accent)]"
                    >
                      Failed to render PDF document.
                    </div>
                  }
                >
                  <div className="relative border border-[var(--color-border-strong)] bg-white shadow-lg">
                    <Page
                      pageNumber={currentPage}
                      width={zoomMode === 'fit' ? fitWidth : undefined}
                      scale={zoomMode === 'custom' ? scale : undefined}
                      renderTextLayer
                      renderAnnotationLayer
                      customTextRenderer={customTextRenderer}
                      loading={
                        <div className="flex h-64 w-56 items-center justify-center bg-[#121416] font-mono text-xs text-[var(--color-cyan)]">
                          <Loader2 className="h-4 w-4 animate-spin" />
                        </div>
                      }
                    />

                    {/* Bounding-Box Signal Vermilion Overlay (when coordinates exist) */}
                    {pdfBBoxes.length > 0 && (
                      <div
                        aria-hidden="true"
                        className="pointer-events-none absolute inset-0"
                      >
                        {pdfBBoxes.map((box, idx) => (
                          <div
                            key={`bbox-${idx}`}
                            className="absolute rounded-[2px] border border-[#F25C2A] bg-[#F25C2A]/20"
                            style={{
                              left: `${box.x}%`,
                              top: `${box.y}%`,
                              width: `${box.width}%`,
                              height: `${box.height}%`,
                            }}
                          />
                        ))}
                      </div>
                    )}
                  </div>
                </Document>

                {/* Extracted Structured Tables on Active Page */}
                {pdfPageTables.length > 0 && (
                  <div className="w-full space-y-2">
                    <div className="flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-[var(--color-cyan)]">
                      <TableIcon className="h-3 w-3" strokeWidth={1.5} />
                      <span>Extracted Tables (Page {currentPage})</span>
                    </div>
                    {pdfPageTables.map((tbl, idx) => (
                      <ExtractedTable
                        key={`pdf-tbl-${idx}`}
                        headers={tbl.headers}
                        rows={tbl.rows}
                      />
                    ))}
                  </div>
                )}
              </div>
            ) : null}
          </div>
        </div>
      )}
    </div>
  );
}
