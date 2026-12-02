import '../lib/pdfWorker';
import {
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
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { useWorkspace } from '../hooks/useWorkspace';
import { api, ApiError } from '../lib/api';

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
  const [manualPage, setManualPage] = useState<{
    key: string;
    page: number;
  } | null>(null);
  const [editingPageInput, setEditingPageInput] = useState<string | null>(null);
  const [zoomMode, setZoomMode] = useState<'fit' | 'custom'>('fit');
  const [scale, setScale] = useState<number>(1.0);
  const [containerWidth, setContainerWidth] = useState<number>(320);

  const viewportRef = useRef<HTMLDivElement | null>(null);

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

  // Fetch authenticated PDF blob whenever citationDocId changes; abort stale requests and revoke URLs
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

  const activeDocState =
    loadedPdf && loadedPdf.docId === citationDocId ? loadedPdf : null;
  const numPages = activeDocState?.numPages ?? 0;

  const currentPage = useMemo(() => {
    const requested =
      manualPage && citationKey && manualPage.key === citationKey
        ? manualPage.page
        : (selectedCitation?.page_number ?? 1);
    const floorClamped = Math.max(1, Math.floor(requested) || 1);
    return numPages > 0 ? Math.min(floorClamped, numPages) : floorClamped;
  }, [manualPage, citationKey, selectedCitation?.page_number, numPages]);

  const isLoadingBlob = Boolean(
    activeWorkspaceId &&
      citationDocId &&
      isLikelyPdf &&
      (!activeDocState || (activeDocState.url === null && !activeDocState.error && !activeDocState.nonPdf)),
  );
  const isNonPdf = Boolean(
    selectedCitation && (!isLikelyPdf || activeDocState?.nonPdf),
  );

  const goToPage = (nextPage: number) => {
    if (!citationKey) return;
    const bounded =
      numPages > 0
        ? Math.min(Math.max(1, nextPage), numPages)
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
              citation in an assistant answer to open the cited PDF page and
              inspect the verified passage here.
            </p>
          </div>
        </div>
      ) : (
        <div className="flex-1 flex flex-col min-h-0 overflow-hidden">
          {/* Pinned Verified Citation Metadata + Excerpt */}
          <div className="border-b border-[var(--color-border)] bg-[var(--color-bg-canvas)]/75 px-3.5 py-3 space-y-2 shrink-0">
            <div className="flex items-center justify-between gap-2 min-w-0">
              <div className="flex items-center gap-1.5 min-w-0">
                <FileText
                  className="h-3.5 w-3.5 shrink-0 text-[var(--color-cyan)]"
                  strokeWidth={1.5}
                />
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
                  title="Jump to cited page"
                  className="shrink-0 rounded-[2px] border border-[var(--color-border-strong)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--color-cyan)] hover:border-[var(--color-accent)] hover:text-[var(--color-accent)] transition-colors duration-150"
                >
                  Cited p.{selectedCitation.page_number}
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
                    disabled={numPages === 0}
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
                  <span>/ {numPages > 0 ? numPages : '—'}</span>
                </form>

                <button
                  type="button"
                  onClick={() => goToPage(currentPage + 1)}
                  disabled={numPages === 0 || currentPage >= numPages || isLoadingBlob}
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
                  disabled={isLoadingBlob || (zoomMode === 'custom' && scale <= MIN_SCALE)}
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
                  disabled={isLoadingBlob || (zoomMode === 'custom' && scale >= MAX_SCALE)}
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

          {/* Scrollable Document Page Viewport */}
          <div
            ref={viewportRef}
            className="flex-1 overflow-auto surface-concrete p-3.5 flex justify-center items-start"
          >
            {isNonPdf ? (
              <div className="w-full rounded-[var(--panel-radius)] border border-[var(--color-border)] surface-paper p-4 space-y-2">
                <p className="font-mono text-[11px] text-[var(--color-cyan)]">
                  Non-PDF Source Passage
                </p>
                <p className="text-xs leading-relaxed text-[var(--color-ink-secondary)]">
                  This citation points to a non-PDF file (
                  <span className="font-mono text-[var(--color-ink-primary)]">
                    {selectedCitation.document_title}
                  </span>
                  ). Full structured slide/document rendering attaches in
                  Subgoal 3; the verified excerpt remains visible above.
                </p>
              </div>
            ) : isLoadingBlob ? (
              <div className="py-12 flex items-center gap-2 font-mono text-xs text-[var(--color-cyan)]">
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
                <div className="border border-[var(--color-border-strong)] bg-white shadow-lg">
                  <Page
                    pageNumber={currentPage}
                    width={zoomMode === 'fit' ? fitWidth : undefined}
                    scale={zoomMode === 'custom' ? scale : undefined}
                    renderTextLayer
                    renderAnnotationLayer
                    loading={
                      <div className="flex h-64 w-56 items-center justify-center bg-[#121416] font-mono text-xs text-[var(--color-cyan)]">
                        <Loader2 className="h-4 w-4 animate-spin" />
                      </div>
                    }
                  />
                </div>
              </Document>
            ) : null}
          </div>
        </div>
      )}
    </div>
  );
}
