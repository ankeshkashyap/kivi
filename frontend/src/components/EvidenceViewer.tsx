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
  Database,
  FileSearch,
  FileText,
  Image as ImageIcon,
  Info,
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
import type {
  CsvDatasetResponse,
  DocumentChunkResponse,
  DocumentResponse,
  DocumentVisualResponse,
} from '../types/api';

const MIN_SCALE = 0.5;
const MAX_SCALE = 2.5;
const SCALE_STEP = 0.15;

type EvidenceTab = 'document' | 'visuals' | 'source';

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

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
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
              <th
                key={idx}
                className="px-2.5 py-1.5 font-medium whitespace-nowrap"
              >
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
    selectedSource,
    selectCitation,
    setSelectedSource,
    toggleEvidence,
  } = useWorkspace();

  const activeDocumentId = selectedCitation
    ? selectedCitation.document_id
    : selectedSource?.kind === 'document'
      ? selectedSource.id
      : null;
  const activeDatasetId =
    !selectedCitation && selectedSource?.kind === 'dataset'
      ? selectedSource.id
      : null;

  const targetKey = selectedCitation
    ? `cite:${selectedCitation.id}:${selectedCitation.page_number ?? 1}`
    : activeDocumentId
      ? `doc:${activeDocumentId}`
      : activeDatasetId
        ? `ds:${activeDatasetId}`
        : null;

  const [tabSelection, setTabSelection] = useState<{
    key: string | null;
    tab: EvidenceTab;
  }>({ key: null, tab: 'document' });

  const activeTab: EvidenceTab = useMemo(() => {
    if (tabSelection.key === targetKey) {
      return tabSelection.tab;
    }
    return activeDatasetId ? 'source' : 'document';
  }, [tabSelection, targetKey, activeDatasetId]);

  const setActiveTab = (tab: EvidenceTab) => {
    setTabSelection({ key: targetKey, tab });
  };

  // Cached metadata, chunks, PDFs, and visual assets
  const [docsById, setDocsById] = useState<Record<string, DocumentResponse>>(
    {},
  );
  const [datasetsById, setDatasetsById] = useState<
    Record<string, CsvDatasetResponse>
  >({});
  const [datasetError, setDatasetError] = useState<string | null>(null);

  const [loadedPdf, setLoadedPdf] = useState<LoadedPdfState | null>(null);
  const [chunksByDocId, setChunksByDocId] = useState<
    Record<string, DocumentChunkResponse[]>
  >({});
  const [chunkErrors, setChunkErrors] = useState<Record<string, string>>({});

  const [visualsByDocId, setVisualsByDocId] = useState<
    Record<string, DocumentVisualResponse[]>
  >({});
  const [visualErrors, setVisualErrors] = useState<Record<string, string>>({});
  const [visualImageUrls, setVisualImageUrls] = useState<
    Record<string, string>
  >({});
  const [visualImageErrors, setVisualImageErrors] = useState<
    Record<string, string>
  >({});
  const [zoomedVisual, setZoomedVisual] =
    useState<DocumentVisualResponse | null>(null);

  const [manualPage, setManualPage] = useState<{
    key: string;
    page: number;
  } | null>(null);
  const [editingPageInput, setEditingPageInput] = useState<string | null>(null);
  const [zoomMode, setZoomMode] = useState<'fit' | 'custom'>('fit');
  const [scale, setScale] = useState<number>(1.0);
  const [containerWidth, setContainerWidth] = useState<number>(320);
  const [pageMetrics, setPageMetrics] = useState<{
    width: number;
    aspect: number;
  }>({ width: 595, aspect: 1.414 });

  const viewportRef = useRef<HTMLDivElement | null>(null);
  const citedChunkRef = useRef<HTMLDivElement | null>(null);
  const createdUrlsRef = useRef<Set<string>>(new Set());
  const pageSlotRefs = useRef<Map<number, HTMLDivElement>>(new Map());
  const programmaticScrollRef = useRef<number | null>(null);
  const scrollTimerRef = useRef<number | null>(null);

  // Revoke all created object URLs on unmount (workspace switch or sign-out)
  useEffect(() => {
    const urlSet = createdUrlsRef.current;
    return () => {
      for (const u of urlSet) {
        URL.revokeObjectURL(u);
      }
      urlSet.clear();
    };
  }, []);

  // Close zoomed visual modal on Escape
  useEffect(() => {
    if (!zoomedVisual) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setZoomedVisual(null);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [zoomedVisual]);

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
  }, [activeTab, activeDocumentId, activeDatasetId]);

  // Fetch document list metadata when activeDocumentId is missing from docsById
  const hasDocMeta = Boolean(activeDocumentId && activeDocumentId in docsById);
  useEffect(() => {
    if (!activeWorkspaceId || !activeDocumentId || hasDocMeta) {
      return;
    }

    const controller = new AbortController();
    api.documents
      .list(activeWorkspaceId, controller.signal)
      .then((docs) => {
        if (controller.signal.aborted) return;
        const map: Record<string, DocumentResponse> = {};
        for (const d of docs) {
          map[d.id] = d;
        }
        setDocsById((prev) => ({ ...prev, ...map }));
      })
      .catch(() => {
        // Non-fatal; fallback title still works from selectedCitation
      });

    return () => controller.abort();
  }, [activeWorkspaceId, activeDocumentId, hasDocMeta]);

  // Fetch CSV dataset schema when activeDatasetId is selected and not cached
  const hasDatasetMeta = Boolean(
    activeDatasetId && activeDatasetId in datasetsById,
  );
  useEffect(() => {
    if (!activeWorkspaceId || !activeDatasetId || hasDatasetMeta) {
      return;
    }

    const controller = new AbortController();
    api.datasets
      .get(activeWorkspaceId, activeDatasetId, controller.signal)
      .then((ds) => {
        if (controller.signal.aborted) return;
        setDatasetsById((prev) => ({ ...prev, [ds.id]: ds }));
        setDatasetError(null);
      })
      .catch((err: unknown) => {
        if (isAbortError(err) || controller.signal.aborted) return;
        setDatasetError(
          err instanceof ApiError
            ? err.message
            : 'Unable to load CSV dataset metadata.',
        );
      });

    return () => controller.abort();
  }, [activeWorkspaceId, activeDatasetId, hasDatasetMeta]);

  const activeDocMeta = activeDocumentId
    ? (docsById[activeDocumentId] ?? null)
    : null;
  const activeDocTitle =
    selectedCitation?.document_title ?? activeDocMeta?.filename ?? 'Document';
  const activeDataset = activeDatasetId
    ? (datasetsById[activeDatasetId] ?? null)
    : null;

  const isLikelyPdf = activeDocumentId
    ? activeDocMeta
      ? activeDocMeta.file_type.toLowerCase() === 'pdf'
      : isPdfFilename(activeDocTitle)
    : false;

  // Fetch authenticated PDF blob whenever activeDocumentId changes (only if not already loaded for this doc)
  const pdfAlreadyLoadedForDoc = Boolean(
    loadedPdf && loadedPdf.docId === activeDocumentId,
  );
  useEffect(() => {
    if (
      !activeWorkspaceId ||
      !activeDocumentId ||
      !isLikelyPdf ||
      pdfAlreadyLoadedForDoc
    ) {
      return;
    }

    const controller = new AbortController();
    const urlSet = createdUrlsRef.current;

    api.documents
      .getFileBlob(activeWorkspaceId, activeDocumentId, controller.signal)
      .then((blob) => {
        if (controller.signal.aborted) return;

        if (blob.type && !blob.type.toLowerCase().includes('pdf')) {
          setLoadedPdf({
            docId: activeDocumentId,
            url: null,
            error: null,
            nonPdf: true,
            numPages: 0,
          });
          return;
        }

        const createdUrl = URL.createObjectURL(blob);
        urlSet.add(createdUrl);
        setLoadedPdf({
          docId: activeDocumentId,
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
          docId: activeDocumentId,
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
    };
  }, [
    activeWorkspaceId,
    activeDocumentId,
    isLikelyPdf,
    pdfAlreadyLoadedForDoc,
  ]);

  // Fetch and cache document chunks per document_id
  const hasCachedChunks = Boolean(
    activeDocumentId && activeDocumentId in chunksByDocId,
  );
  useEffect(() => {
    if (!activeWorkspaceId || !activeDocumentId || hasCachedChunks) {
      return;
    }

    const controller = new AbortController();
    api.documents
      .listChunks(activeWorkspaceId, activeDocumentId, controller.signal)
      .then((chunks) => {
        if (controller.signal.aborted) return;
        setChunksByDocId((prev) => ({ ...prev, [activeDocumentId]: chunks }));
      })
      .catch((err: unknown) => {
        if (isAbortError(err) || controller.signal.aborted) return;
        setChunkErrors((prev) => ({
          ...prev,
          [activeDocumentId]:
            err instanceof ApiError
              ? err.message
              : 'Unable to load document passages.',
        }));
      });

    return () => {
      controller.abort();
    };
  }, [activeWorkspaceId, activeDocumentId, hasCachedChunks]);

  // Fetch and cache extracted visual metadata per document_id
  const hasCachedVisuals = Boolean(
    activeDocumentId && activeDocumentId in visualsByDocId,
  );
  useEffect(() => {
    if (!activeWorkspaceId || !activeDocumentId || hasCachedVisuals) {
      return;
    }

    const controller = new AbortController();
    api.documents
      .listVisuals(activeWorkspaceId, activeDocumentId, controller.signal)
      .then((visuals) => {
        if (controller.signal.aborted) return;
        setVisualsByDocId((prev) => ({
          ...prev,
          [activeDocumentId]: visuals,
        }));
      })
      .catch((err: unknown) => {
        if (isAbortError(err) || controller.signal.aborted) return;
        setVisualErrors((prev) => ({
          ...prev,
          [activeDocumentId]:
            err instanceof ApiError
              ? err.message
              : 'Unable to load extracted visuals.',
        }));
      });

    return () => controller.abort();
  }, [activeWorkspaceId, activeDocumentId, hasCachedVisuals]);

  const docChunks = useMemo(
    () => (activeDocumentId ? (chunksByDocId[activeDocumentId] ?? []) : []),
    [activeDocumentId, chunksByDocId],
  );

  const docVisuals = useMemo(
    () => (activeDocumentId ? (visualsByDocId[activeDocumentId] ?? []) : []),
    [activeDocumentId, visualsByDocId],
  );

  // Lazily fetch authenticated visual image blobs when the Visuals tab is opened
  useEffect(() => {
    if (
      activeTab !== 'visuals' ||
      !activeWorkspaceId ||
      !activeDocumentId ||
      docVisuals.length === 0
    ) {
      return;
    }

    const pendingVisuals = docVisuals.filter(
      (v) => !(v.id in visualImageUrls) && !(v.id in visualImageErrors),
    );
    if (pendingVisuals.length === 0) return;

    const controller = new AbortController();
    const urlSet = createdUrlsRef.current;

    for (const visual of pendingVisuals) {
      api.documents
        .getVisualImageBlob(
          activeWorkspaceId,
          activeDocumentId,
          visual.id,
          controller.signal,
        )
        .then((blob) => {
          if (controller.signal.aborted) return;
          const imgUrl = URL.createObjectURL(blob);
          urlSet.add(imgUrl);
          setVisualImageUrls((prev) => ({ ...prev, [visual.id]: imgUrl }));
        })
        .catch((err: unknown) => {
          if (isAbortError(err) || controller.signal.aborted) return;
          setVisualImageErrors((prev) => ({
            ...prev,
            [visual.id]:
              err instanceof ApiError
                ? err.message
                : 'Unable to load visual image.',
          }));
        });
    }

    return () => controller.abort();
  }, [
    activeTab,
    activeWorkspaceId,
    activeDocumentId,
    docVisuals,
    visualImageUrls,
    visualImageErrors,
  ]);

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
    if (!activeDocumentId) return 'pdf';
    if (loadedPdf?.docId === activeDocumentId && loadedPdf.nonPdf) {
      const fmt = getDocumentFormat(activeDocTitle, docChunks);
      return fmt === 'pdf' ? 'text' : fmt;
    }
    return getDocumentFormat(activeDocTitle, docChunks);
  }, [activeDocumentId, loadedPdf, activeDocTitle, docChunks]);

  const isNonPdf = Boolean(
    activeDocumentId &&
      (docFormat !== 'pdf' ||
        (loadedPdf?.docId === activeDocumentId && loadedPdf.nonPdf)),
  );

  const pptxSlides = useMemo(() => {
    if (docFormat !== 'pptx' || docChunks.length === 0) return [];
    const grouped = new Map<
      number,
      {
        slideNumber: number;
        title: string | null;
        chunks: DocumentChunkResponse[];
      }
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
    loadedPdf && loadedPdf.docId === activeDocumentId ? loadedPdf : null;
  const pdfNumPages = activeDocState?.numPages ?? 0;

  const totalPages = docFormat === 'pptx' ? pptxSlides.length : pdfNumPages;

  const currentPage = useMemo(() => {
    const requested =
      manualPage && targetKey && manualPage.key === targetKey
        ? manualPage.page
        : (selectedCitation?.page_number ?? 1);
    const floorClamped = Math.max(1, Math.floor(requested) || 1);
    return totalPages > 0 ? Math.min(floorClamped, totalPages) : floorClamped;
  }, [manualPage, targetKey, selectedCitation?.page_number, totalPages]);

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
    if (
      activeTab === 'document' &&
      (docFormat === 'docx' || docFormat === 'text')
    ) {
      citedChunkRef.current?.scrollIntoView({
        behavior: 'smooth',
        block: 'center',
      });
    }
  }, [activeTab, docFormat, matchedChunk?.id, docChunks.length]);

  const highlightRegex = useMemo(
    () =>
      selectedCitation ? buildHighlightRegex(selectedCitation.quote) : null,
    [selectedCitation],
  );

  const citedPageNum = selectedCitation
    ? (selectedCitation.page_number ?? 1)
    : null;

  const citedBBoxes = useMemo(
    () =>
      citedPageNum !== null
        ? extractNormalizedBBoxes(matchedChunk, citedPageNum)
        : [],
    [citedPageNum, matchedChunk],
  );

  const citedTextRenderer = useCallback(
    ({ str }: { str: string }) => highlightPdfTextItem(str, highlightRegex),
    [highlightRegex],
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
      activeDocumentId &&
      !isNonPdf &&
      (!activeDocState ||
        (activeDocState.url === null &&
          !activeDocState.error &&
          !activeDocState.nonPdf)),
  );
  const isLoadingChunks = Boolean(
    activeWorkspaceId &&
      activeDocumentId &&
      !hasCachedChunks &&
      !(activeDocumentId in chunkErrors),
  );

  const scrollToPdfPage = useCallback((pageNum: number, smooth = true) => {
    const slot = pageSlotRefs.current.get(pageNum);
    if (!slot) return;
    programmaticScrollRef.current = pageNum;
    if (scrollTimerRef.current !== null) {
      window.clearTimeout(scrollTimerRef.current);
    }
    slot.scrollIntoView({
      block: 'start',
      inline: 'nearest',
      behavior: smooth ? 'smooth' : 'auto',
    });
    scrollTimerRef.current = window.setTimeout(() => {
      programmaticScrollRef.current = null;
      scrollTimerRef.current = null;
    }, 550);
  }, []);

  const goToPage = useCallback(
    (nextPage: number) => {
      if (!targetKey) return;
      const bounded =
        totalPages > 0
          ? Math.min(Math.max(1, nextPage), totalPages)
          : Math.max(1, nextPage);
      setManualPage({ key: targetKey, page: bounded });
      setEditingPageInput(null);
      if (docFormat === 'pdf') {
        requestAnimationFrame(() => scrollToPdfPage(bounded, true));
      }
    },
    [targetKey, totalPages, docFormat, scrollToPdfPage],
  );

  // Sync horizontal strip scroll position when citation changes
  useEffect(() => {
    if (
      activeTab !== 'document' ||
      isNonPdf ||
      pdfNumPages === 0 ||
      !selectedCitation
    ) {
      return;
    }
    const targetPage = Math.min(
      Math.max(1, selectedCitation.page_number ?? 1),
      pdfNumPages,
    );
    const raf = requestAnimationFrame(() => scrollToPdfPage(targetPage, true));
    return () => cancelAnimationFrame(raf);
  }, [
    activeTab,
    isNonPdf,
    pdfNumPages,
    selectedCitation,
    scrollToPdfPage,
  ]);

  // Two-way sync: update active page indicator as user scrolls vertically
  useEffect(() => {
    const root = viewportRef.current;
    if (
      !root ||
      activeTab !== 'document' ||
      isNonPdf ||
      pdfNumPages === 0 ||
      !targetKey
    ) {
      return;
    }

    const observer = new IntersectionObserver(
      (entries) => {
        let bestPage: number | null = null;
        let bestRatio = 0;
        for (const entry of entries) {
          if (entry.isIntersecting && entry.intersectionRatio >= 0.4) {
            const p = Number(entry.target.getAttribute('data-page'));
            if (Number.isFinite(p) && entry.intersectionRatio > bestRatio) {
              bestRatio = entry.intersectionRatio;
              bestPage = p;
            }
          }
        }
        if (bestPage === null) return;

        if (programmaticScrollRef.current !== null) {
          if (bestPage === programmaticScrollRef.current) {
            programmaticScrollRef.current = null;
          } else {
            return;
          }
        }

        setManualPage((prev) =>
          prev && prev.key === targetKey && prev.page === bestPage
            ? prev
            : { key: targetKey, page: bestPage },
        );
      },
      { root, threshold: [0.4, 0.65] },
    );

    for (const slot of pageSlotRefs.current.values()) {
      observer.observe(slot);
    }

    return () => observer.disconnect();
  }, [activeTab, isNonPdf, pdfNumPages, targetKey, activeDocState?.url]);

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

  const handleClearSelection = () => {
    if (selectedCitation) {
      selectCitation(null);
    } else {
      setSelectedSource(null);
    }
  };

  const fitWidth = Math.max(220, containerWidth - 28);
  const hasAnyTarget = Boolean(activeDocumentId || activeDatasetId);
  const distinctPageCount = useMemo(() => {
    const set = new Set<number>();
    for (const c of docChunks) {
      if (c.page_number !== null) set.add(c.page_number);
    }
    return set.size;
  }, [docChunks]);

  return (
    <div className="flex flex-1 flex-col h-full min-h-0 overflow-hidden">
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
          {hasAnyTarget && (
            <button
              type="button"
              onClick={handleClearSelection}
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

      {/* Top Segmented Switcher: Document / Page | Visuals (N) | Source Info */}
      {hasAnyTarget && (
        <div
          role="tablist"
          aria-label="Evidence inspector views"
          className="grid grid-cols-3 border-b border-[var(--color-border)] bg-[var(--color-bg-canvas)]/80 shrink-0"
        >
          {(
            [
              {
                id: 'document',
                label: 'Document / Page',
                disabled: Boolean(activeDatasetId),
              },
              {
                id: 'visuals',
                label: `Visuals (${activeDocumentId ? docVisuals.length : 0})`,
                disabled: Boolean(activeDatasetId),
              },
              {
                id: 'source',
                label: 'Source Info',
                disabled: false,
              },
            ] as const
          ).map((tab) => {
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={isActive}
                disabled={tab.disabled}
                onClick={() => setActiveTab(tab.id)}
                className={`py-2 px-1.5 font-mono text-[10px] border-b-2 transition-colors duration-150 truncate ${
                  isActive
                    ? 'border-[var(--color-accent)] text-[var(--color-ink-display)] bg-[var(--color-bg-subtle)]'
                    : 'border-transparent text-[var(--color-ink-secondary)] hover:text-[var(--color-ink-primary)] disabled:opacity-40 disabled:cursor-not-allowed'
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </div>
      )}

      {!hasAnyTarget ? (
        <div className="flex-1 min-h-0 overflow-y-auto p-4">
          <div className="rounded-[var(--panel-radius)] border border-[var(--color-border)] bg-[var(--color-bg-canvas)]/70 p-4 space-y-2">
            <p className="font-mono text-[11px] text-[var(--color-cyan)]">
              Evidence Viewer Ready
            </p>
            <p className="text-xs leading-relaxed text-[var(--color-ink-secondary)]">
              Click any verified{' '}
              <code className="font-mono text-[var(--color-cyan)]">[N]</code>{' '}
              citation in chat—or select a document or CSV dataset in Sources—to
              inspect pages, extracted diagrams, and schema metadata.
            </p>
          </div>
        </div>
      ) : activeTab === 'source' ? (
        /* Source / Dataset Inspector Tab */
        <div className="flex-1 min-h-0 overflow-y-auto surface-concrete p-4 space-y-3">
          {activeDatasetId ? (
            datasetError ? (
              <div
                role="alert"
                className="rounded-[var(--panel-radius)] border border-[var(--color-accent-border)] bg-[var(--color-accent-soft)] p-3.5 flex items-start gap-2 text-xs text-[var(--color-accent)]"
              >
                <AlertCircle className="h-4 w-4 mt-0.5 shrink-0" />
                <span>{datasetError}</span>
              </div>
            ) : !activeDataset ? (
              <div className="py-10 flex items-center justify-center gap-2 font-mono text-xs text-[var(--color-cyan)]">
                <Loader2 className="h-4 w-4 animate-spin text-[var(--color-accent)]" />
                <span>Loading CSV schema...</span>
              </div>
            ) : (
              <div className="space-y-3">
                <div className="rounded-[var(--panel-radius)] border border-[var(--color-border-strong)] surface-paper p-3.5 space-y-2.5">
                  <div className="flex items-center gap-2 min-w-0">
                    <Database
                      className="h-4 w-4 text-[var(--color-cyan)] shrink-0"
                      strokeWidth={1.5}
                    />
                    <h3 className="truncate text-xs font-medium text-[var(--color-ink-display)]">
                      {activeDataset.name}
                    </h3>
                  </div>

                  <div className="grid grid-cols-3 gap-2">
                    <div className="rounded-[var(--control-radius)] border border-[var(--color-border)] bg-[var(--color-bg-canvas)]/75 px-2.5 py-1.5">
                      <p className="font-mono text-[10px] text-[var(--color-ink-secondary)]">
                        ROWS
                      </p>
                      <p className="font-mono text-xs font-medium text-[var(--color-ink-display)]">
                        {activeDataset.row_count.toLocaleString()}
                      </p>
                    </div>
                    <div className="rounded-[var(--control-radius)] border border-[var(--color-border)] bg-[var(--color-bg-canvas)]/75 px-2.5 py-1.5">
                      <p className="font-mono text-[10px] text-[var(--color-ink-secondary)]">
                        COLS
                      </p>
                      <p className="font-mono text-xs font-medium text-[var(--color-ink-display)]">
                        {activeDataset.column_count}
                      </p>
                    </div>
                    <div className="rounded-[var(--control-radius)] border border-[var(--color-border)] bg-[var(--color-bg-canvas)]/75 px-2.5 py-1.5">
                      <p className="font-mono text-[10px] text-[var(--color-ink-secondary)]">
                        SIZE
                      </p>
                      <p className="font-mono text-xs font-medium text-[var(--color-ink-display)]">
                        {formatBytes(activeDataset.file_size_bytes)}
                      </p>
                    </div>
                  </div>
                </div>

                <div className="overflow-x-auto rounded-[var(--panel-radius)] border border-[var(--color-border)] surface-paper">
                  <table className="w-full border-collapse text-left text-xs">
                    <thead className="border-b border-[var(--color-border)] bg-[var(--color-bg-canvas)] font-mono text-[10px] uppercase tracking-wider text-[var(--color-ink-display)]">
                      <tr>
                        <th className="px-2.5 py-2 font-medium">Column</th>
                        <th className="px-2.5 py-2 font-medium">Type</th>
                        <th className="px-2.5 py-2 font-medium">Nulls</th>
                        <th className="px-2.5 py-2 font-medium">Distinct</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--color-border)]">
                      {activeDataset.columns_schema.map((col) => (
                        <tr
                          key={col.name}
                          className="hover:bg-[var(--color-bg-elevated)]/60"
                        >
                          <td className="px-2.5 py-1.5 font-mono text-[11px] text-[var(--color-ink-display)]">
                            <div>{col.name}</div>
                            {col.sample_values.length > 0 && (
                              <div className="truncate max-w-[140px] text-[10px] text-[var(--color-ink-secondary)]">
                                {col.sample_values.slice(0, 2).join(', ')}
                              </div>
                            )}
                          </td>
                          <td className="px-2.5 py-1.5 font-mono text-[10px] text-[var(--color-cyan)] whitespace-nowrap">
                            {col.logical_type}
                          </td>
                          <td className="px-2.5 py-1.5 font-mono text-[11px] text-[var(--color-ink-secondary)]">
                            {col.null_count}
                          </td>
                          <td className="px-2.5 py-1.5 font-mono text-[11px] text-[var(--color-ink-secondary)]">
                            {col.distinct_count}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )
          ) : (
            <div className="space-y-3">
              <div className="rounded-[var(--panel-radius)] border border-[var(--color-border-strong)] surface-paper p-3.5 space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <Info
                      className="h-4 w-4 text-[var(--color-cyan)] shrink-0"
                      strokeWidth={1.5}
                    />
                    <h3 className="truncate text-xs font-medium text-[var(--color-ink-display)]">
                      {activeDocTitle}
                    </h3>
                  </div>
                  <span className="shrink-0 rounded-[2px] border border-[var(--color-border)] bg-[var(--color-bg-canvas)] px-1.5 py-0.5 font-mono text-[10px] uppercase text-[var(--color-cyan)]">
                    {activeDocMeta?.file_type ?? docFormat}
                  </span>
                </div>

                <div className="grid grid-cols-3 gap-2">
                  <div className="rounded-[var(--control-radius)] border border-[var(--color-border)] bg-[var(--color-bg-canvas)]/75 px-2.5 py-1.5">
                    <p className="font-mono text-[10px] text-[var(--color-ink-secondary)]">
                      CHUNKS
                    </p>
                    <p className="font-mono text-xs font-medium text-[var(--color-ink-display)]">
                      {docChunks.length}
                    </p>
                  </div>
                  <div className="rounded-[var(--control-radius)] border border-[var(--color-border)] bg-[var(--color-bg-canvas)]/75 px-2.5 py-1.5">
                    <p className="font-mono text-[10px] text-[var(--color-ink-secondary)]">
                      PAGES
                    </p>
                    <p className="font-mono text-xs font-medium text-[var(--color-ink-display)]">
                      {distinctPageCount || pdfNumPages || '—'}
                    </p>
                  </div>
                  <div className="rounded-[var(--control-radius)] border border-[var(--color-border)] bg-[var(--color-bg-canvas)]/75 px-2.5 py-1.5">
                    <p className="font-mono text-[10px] text-[var(--color-ink-secondary)]">
                      VISUALS
                    </p>
                    <p className="font-mono text-xs font-medium text-[var(--color-ink-display)]">
                      {docVisuals.length}
                    </p>
                  </div>
                </div>

                {activeDocMeta && (
                  <div className="flex items-center justify-between font-mono text-[10px] text-[var(--color-ink-secondary)] pt-0.5">
                    <span>Status: {activeDocMeta.status}</span>
                    <span>{formatBytes(activeDocMeta.file_size_bytes)}</span>
                  </div>
                )}
              </div>

              {isLoadingChunks ? (
                <div className="py-8 flex items-center justify-center gap-2 font-mono text-xs text-[var(--color-cyan)]">
                  <Loader2 className="h-4 w-4 animate-spin text-[var(--color-accent)]" />
                  <span>Loading document outline...</span>
                </div>
              ) : docChunks.length === 0 ? (
                <div className="rounded-[var(--panel-radius)] border border-[var(--color-border)] surface-paper p-3.5 text-xs text-[var(--color-ink-secondary)]">
                  No indexed chunks available for this document yet.
                </div>
              ) : (
                <div className="space-y-1.5">
                  <p className="font-mono text-[10px] uppercase tracking-wider text-[var(--color-ink-secondary)]">
                    Indexed Passages ({docChunks.length})
                  </p>
                  {docChunks.map((chunk) => (
                    <button
                      key={chunk.id}
                      type="button"
                      onClick={() => {
                        if (chunk.page_number !== null) {
                          goToPage(chunk.page_number);
                        }
                        setActiveTab('document');
                      }}
                      className="w-full text-left rounded-[var(--control-radius)] border border-[var(--color-border)] surface-paper hover:border-[var(--color-border-strong)] p-2.5 space-y-1 transition-colors duration-150"
                    >
                      <div className="flex items-center justify-between gap-2 font-mono text-[10px]">
                        <span className="truncate text-[var(--color-cyan)]">
                          {chunk.section_heading ||
                            `Passage ${chunk.chunk_index + 1}`}
                        </span>
                        {chunk.page_number !== null && (
                          <span className="shrink-0 text-[var(--color-accent)]">
                            p.{chunk.page_number}
                          </span>
                        )}
                      </div>
                      <p className="line-clamp-2 text-[11px] leading-snug text-[var(--color-ink-secondary)]">
                        {chunk.content}
                      </p>
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      ) : activeTab === 'visuals' ? (
        /* Extracted Visual Assets Gallery Tab */
        <div className="flex-1 min-h-0 overflow-y-auto surface-concrete p-4 space-y-3">
          {activeDocumentId && visualErrors[activeDocumentId] ? (
            <div
              role="alert"
              className="rounded-[var(--panel-radius)] border border-[var(--color-accent-border)] bg-[var(--color-accent-soft)] p-3.5 flex items-start gap-2 text-xs text-[var(--color-accent)]"
            >
              <AlertCircle className="h-4 w-4 mt-0.5 shrink-0" />
              <span>{visualErrors[activeDocumentId]}</span>
            </div>
          ) : docVisuals.length === 0 ? (
            <div className="rounded-[var(--panel-radius)] border border-[var(--color-border)] surface-paper p-4 space-y-1.5">
              <div className="flex items-center gap-2 font-mono text-[11px] text-[var(--color-cyan)]">
                <ImageIcon className="h-3.5 w-3.5" strokeWidth={1.5} />
                <span>No Extracted Visuals</span>
              </div>
              <p className="text-xs leading-relaxed text-[var(--color-ink-secondary)]">
                This document has 0 extracted diagrams, figures, or OCR page
                scans.
              </p>
            </div>
          ) : (
            <div className="space-y-3">
              {docVisuals.map((visual) => {
                const imgUrl = visualImageUrls[visual.id];
                const imgErr = visualImageErrors[visual.id];
                return (
                  <article
                    key={visual.id}
                    className="rounded-[var(--panel-radius)] border border-[var(--color-border)] surface-paper overflow-hidden"
                  >
                    <div className="px-3 py-2 border-b border-[var(--color-border)] flex items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5 font-mono text-[10px]">
                        {visual.page_number !== null && (
                          <span className="rounded-[2px] border border-[var(--color-border-strong)] px-1.5 py-0.5 text-[var(--color-cyan)]">
                            Page {visual.page_number}
                          </span>
                        )}
                        <span className="uppercase text-[var(--color-ink-secondary)]">
                          {visual.element_type.replace('_', ' ')}
                        </span>
                      </div>
                      {imgUrl && (
                        <button
                          type="button"
                          onClick={() => setZoomedVisual(visual)}
                          aria-label={`Expand visual from page ${visual.page_number ?? 1}`}
                          className="p-1 rounded-[2px] text-[var(--color-ink-secondary)] hover:text-[var(--color-cyan)] transition-colors duration-150"
                        >
                          <Maximize2 className="h-3.5 w-3.5" strokeWidth={1.5} />
                        </button>
                      )}
                    </div>

                    <div className="bg-[#0A0B0C] p-2 flex items-center justify-center min-h-[120px]">
                      {imgErr ? (
                        <span className="font-mono text-[11px] text-[var(--color-accent)]">
                          {imgErr}
                        </span>
                      ) : !imgUrl ? (
                        <div className="flex items-center gap-2 font-mono text-[11px] text-[var(--color-cyan)]">
                          <Loader2 className="h-3.5 w-3.5 animate-spin text-[var(--color-accent)]" />
                          <span>Loading image...</span>
                        </div>
                      ) : (
                        <button
                          type="button"
                          onClick={() => setZoomedVisual(visual)}
                          className="w-full flex items-center justify-center focus:outline-none"
                        >
                          <img
                            src={imgUrl}
                            alt={
                              visual.description ||
                              `Extracted visual from page ${visual.page_number ?? 1}`
                            }
                            className="max-h-48 w-auto object-contain rounded-[2px]"
                          />
                        </button>
                      )}
                    </div>

                    {(visual.description || visual.extracted_text) && (
                      <div className="px-3 py-2.5 border-t border-[var(--color-border)] space-y-1">
                        {visual.description && (
                          <p className="text-xs leading-relaxed text-[var(--color-ink-primary)]">
                            {visual.description}
                          </p>
                        )}
                        {!visual.description && visual.extracted_text && (
                          <p className="text-[11px] leading-relaxed text-[var(--color-ink-secondary)] line-clamp-4">
                            {visual.extracted_text}
                          </p>
                        )}
                      </div>
                    )}
                  </article>
                );
              })}
            </div>
          )}
        </div>
      ) : (
        /* Document / Page Tab */
        <div className="flex-1 flex flex-col min-h-0 overflow-hidden">
          {/* Pinned Verified Citation Metadata + Excerpt (when citation is active) */}
          {selectedCitation ? (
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
          ) : (
            <div className="border-b border-[var(--color-border)] bg-[var(--color-bg-canvas)]/75 px-3.5 py-2.5 flex items-center justify-between gap-2 shrink-0">
              <div className="flex items-center gap-1.5 min-w-0">
                <FileText
                  className="h-3.5 w-3.5 shrink-0 text-[var(--color-cyan)]"
                  strokeWidth={1.5}
                />
                <h3
                  title={activeDocTitle}
                  className="truncate text-xs font-medium text-[var(--color-ink-display)]"
                >
                  {activeDocTitle}
                </h3>
              </div>
              <span className="font-mono text-[10px] text-[var(--color-ink-secondary)] shrink-0">
                Source preview
              </span>
            </div>
          )}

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
            className="flex-1 min-h-0 overflow-auto surface-concrete p-3.5"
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
              ) : activeDocumentId && chunkErrors[activeDocumentId] ? (
                <div
                  role="alert"
                  className="rounded-[var(--panel-radius)] border border-[var(--color-accent-border)] bg-[var(--color-accent-soft)] p-3.5 flex items-start gap-2 text-xs text-[var(--color-accent)]"
                >
                  <AlertCircle className="h-4 w-4 mt-0.5 shrink-0" />
                  <span>{chunkErrors[activeDocumentId]}</span>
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
                  No extracted text chunks available for this document yet.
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
              <Document
                file={activeDocState.url}
                onLoadSuccess={({ numPages: nextTotal }) => {
                  setLoadedPdf((prev) =>
                    prev && prev.docId === activeDocumentId
                      ? { ...prev, numPages: nextTotal, error: null }
                      : prev,
                  );
                }}
                onLoadError={(err) => {
                  setLoadedPdf((prev) =>
                    prev && prev.docId === activeDocumentId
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
                  <div className="py-12 flex items-center justify-center gap-2 font-mono text-xs text-[var(--color-cyan)]">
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
                className="min-w-full w-max flex flex-col gap-4"
              >
                {Array.from(
                  { length: Math.max(1, pdfNumPages) },
                  (_, idx) => idx + 1,
                ).map((pageNum) => {
                  const isNearActive = Math.abs(pageNum - currentPage) <= 2;
                  const isCitedPage = citedPageNum === pageNum;
                  const slotWidth =
                    zoomMode === 'fit'
                      ? fitWidth
                      : Math.round(pageMetrics.width * scale);
                  const slotHeight = Math.round(slotWidth * pageMetrics.aspect);

                  return (
                    <div
                      key={`pdf-page-${pageNum}`}
                      ref={(el) => {
                        if (el) {
                          pageSlotRefs.current.set(pageNum, el);
                        } else {
                          pageSlotRefs.current.delete(pageNum);
                        }
                      }}
                      data-page={pageNum}
                      className="shrink-0 mx-auto flex flex-col items-center gap-1.5"
                    >
                      {isNearActive ? (
                        <div
                          className={`relative border bg-white shadow-lg ${
                            isCitedPage
                              ? 'border-[var(--color-accent)]'
                              : 'border-[var(--color-border-strong)]'
                          }`}
                        >
                          <Page
                            pageNumber={pageNum}
                            width={zoomMode === 'fit' ? fitWidth : undefined}
                            scale={zoomMode === 'custom' ? scale : undefined}
                            renderTextLayer
                            renderAnnotationLayer
                            customTextRenderer={
                              isCitedPage ? citedTextRenderer : undefined
                            }
                            onLoadSuccess={(page) => {
                              if (
                                page.originalWidth > 0 &&
                                page.originalHeight > 0
                              ) {
                                const nextAspect =
                                  page.originalHeight / page.originalWidth;
                                setPageMetrics((prev) =>
                                  Math.abs(prev.width - page.originalWidth) > 2 ||
                                  Math.abs(prev.aspect - nextAspect) > 0.02
                                    ? {
                                        width: page.originalWidth,
                                        aspect: nextAspect,
                                      }
                                    : prev,
                                );
                              }
                            }}
                            loading={
                              <div
                                style={{ width: slotWidth, height: slotHeight }}
                                className="flex items-center justify-center bg-[#121416] font-mono text-xs text-[var(--color-cyan)]"
                              >
                                <Loader2 className="h-4 w-4 animate-spin" />
                              </div>
                            }
                          />

                          {/* Bounding-Box Signal Vermilion Overlay (when coordinates exist) */}
                          {isCitedPage && citedBBoxes.length > 0 && (
                            <div
                              aria-hidden="true"
                              className="pointer-events-none absolute inset-0"
                            >
                              {citedBBoxes.map((box, idx) => (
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
                      ) : (
                        <div
                          style={{ width: slotWidth, height: slotHeight }}
                          className="flex flex-col items-center justify-center gap-1 border border-[var(--color-border)] bg-[var(--color-bg-surface)]/80 font-mono text-[11px] text-[var(--color-ink-secondary)]"
                        >
                          <span>Page {pageNum}</span>
                          {isCitedPage && (
                            <span className="text-[10px] text-[var(--color-accent)]">
                              Cited
                            </span>
                          )}
                        </div>
                      )}

                      <span
                        className={`font-mono text-[10px] ${
                          isCitedPage
                            ? 'text-[var(--color-accent)]'
                            : pageNum === currentPage
                              ? 'text-[var(--color-cyan)]'
                              : 'text-[var(--color-ink-secondary)]'
                        }`}
                      >
                        Page {pageNum}
                        {isCitedPage ? ' · Cited' : ''}
                      </span>
                    </div>
                  );
                })}
              </Document>
            ) : null}
          </div>

          {/* Extracted Structured Tables on Active Page */}
          {!isNonPdf && activeDocState?.url && pdfPageTables.length > 0 && (
            <div className="shrink-0 max-h-44 overflow-y-auto border-t border-[var(--color-border)] surface-paper p-3 space-y-2">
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
      )}

      {/* Smoked-Glass Visual Zoom Modal */}
      {zoomedVisual && visualImageUrls[zoomedVisual.id] && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-[#0a0b0c]/85 backdrop-blur-xs p-4"
          role="dialog"
          aria-modal="true"
          aria-label="Expanded visual asset"
          onClick={(e) => {
            if (e.target === e.currentTarget) setZoomedVisual(null);
          }}
        >
          <div className="max-w-4xl w-full rounded-[var(--panel-radius)] border surface-smoked-glass overflow-hidden">
            <div className="px-4 py-2.5 border-b border-[var(--color-border)] flex items-center justify-between gap-3">
              <div className="flex items-center gap-2 font-mono text-xs text-[var(--color-cyan)]">
                {zoomedVisual.page_number !== null && (
                  <span>Page {zoomedVisual.page_number}</span>
                )}
                <span className="uppercase text-[var(--color-ink-secondary)]">
                  · {zoomedVisual.element_type.replace('_', ' ')}
                </span>
              </div>
              <button
                type="button"
                onClick={() => setZoomedVisual(null)}
                aria-label="Close expanded visual"
                className="p-1 text-[var(--color-ink-secondary)] hover:text-[var(--color-ink-display)]"
              >
                <X className="h-4 w-4" strokeWidth={1.5} />
              </button>
            </div>
            <div className="bg-[#0A0B0C] p-4 flex items-center justify-center max-h-[75vh] overflow-auto">
              <img
                src={visualImageUrls[zoomedVisual.id]}
                alt={
                  zoomedVisual.description ||
                  `Expanded visual from page ${zoomedVisual.page_number ?? 1}`
                }
                className="max-h-[68vh] w-auto object-contain"
              />
            </div>
            {zoomedVisual.description && (
              <div className="px-4 py-3 border-t border-[var(--color-border)] text-xs leading-relaxed text-[var(--color-ink-primary)]">
                {zoomedVisual.description}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
