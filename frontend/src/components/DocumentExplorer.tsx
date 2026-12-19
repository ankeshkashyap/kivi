import { useRef, useState, type ChangeEvent, type DragEvent } from 'react';
import {
  AlertCircle,
  ChevronDown,
  ChevronRight,
  Database,
  FileText,
  Loader2,
  Plus,
  RefreshCw,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import {
  isActiveIngestionStatus,
  useDocumentPolling,
} from '../hooks/useDocumentPolling';
import { useWorkspace } from '../hooks/useWorkspace';
import { ApiError } from '../lib/api';

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatStageLabel(status: string, stage?: string): string {
  const raw = (stage && isActiveIngestionStatus(status) ? stage : status)
    .trim()
    .toLowerCase();
  switch (raw) {
    case 'queued':
      return 'Queued';
    case 'pending':
      return 'Pending';
    case 'uploaded':
      return 'Uploaded';
    case 'processing':
      return 'Processing';
    case 'extracting':
      return 'Extracting';
    case 'ocr_processing':
      return 'OCR';
    case 'visual_analysis':
      return 'Vision';
    case 'chunking':
      return 'Chunking';
    case 'embedding':
      return 'Embedding';
    case 'indexing':
      return 'Indexing';
    case 'completed':
      return 'Ready';
    case 'partially_completed':
      return 'Partial';
    case 'failed':
      return 'Failed';
    default:
      return raw || 'Unknown';
  }
}

export function DocumentExplorer() {
  const { activeWorkspaceId, selectedSource, setSelectedSource } =
    useWorkspace();
  const {
    documents,
    datasets,
    jobsByDocId,
    loading,
    error,
    isPolling,
    refresh,
    uploadDocument,
    deleteDocument,
    uploadDataset,
    deleteDataset,
  } = useDocumentPolling(activeWorkspaceId);

  const docInputRef = useRef<HTMLInputElement | null>(null);
  const csvInputRef = useRef<HTMLInputElement | null>(null);

  const [uploadingDoc, setUploadingDoc] = useState(false);
  const [uploadingCsv, setUploadingCsv] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [expandedDatasetIds, setExpandedDatasetIds] = useState<
    Record<string, boolean>
  >({});
  const [confirmDelete, setConfirmDelete] = useState<{
    kind: 'document' | 'dataset';
    id: string;
  } | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const handleDocUpload = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;

    setActionError(null);
    setUploadingDoc(true);
    try {
      const res = await uploadDocument(file);
      setSelectedSource({ kind: 'document', id: res.document.id });
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setActionError(err.message);
      } else {
        setActionError('Failed to upload document.');
      }
    } finally {
      setUploadingDoc(false);
    }
  };

  const handleCsvUpload = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;

    setActionError(null);
    setUploadingCsv(true);
    try {
      const created = await uploadDataset(file);
      setSelectedSource({ kind: 'dataset', id: created.id });
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setActionError(err.message);
      } else {
        setActionError('Failed to upload CSV dataset.');
      }
    } finally {
      setUploadingCsv(false);
    }
  };

  const handleConfirmDelete = async (
    kind: 'document' | 'dataset',
    id: string,
  ) => {
    setActionError(null);
    setDeletingId(id);
    try {
      if (kind === 'document') {
        await deleteDocument(id);
      } else {
        await deleteDataset(id);
      }
      if (selectedSource?.kind === kind && selectedSource.id === id) {
        setSelectedSource(null);
      }
      setConfirmDelete(null);
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setActionError(err.message);
      } else {
        setActionError(`Failed to delete ${kind}.`);
      }
    } finally {
      setDeletingId(null);
    }
  };

  const toggleDatasetSchema = (datasetId: string) => {
    setExpandedDatasetIds((prev) => ({
      ...prev,
      [datasetId]: !prev[datasetId],
    }));
  };

  const handleDropFiles = async (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (!file || !activeWorkspaceId) return;

    const ext = file.name.split('.').pop()?.toLowerCase() ?? '';
    setActionError(null);
    if (ext === 'csv') {
      setUploadingCsv(true);
      try {
        const created = await uploadDataset(file);
        setSelectedSource({ kind: 'dataset', id: created.id });
      } catch (err: unknown) {
        setActionError(
          err instanceof ApiError ? err.message : 'Failed to upload CSV dataset.',
        );
      } finally {
        setUploadingCsv(false);
      }
      return;
    }

    if (['pdf', 'docx', 'pptx', 'txt', 'md'].includes(ext)) {
      setUploadingDoc(true);
      try {
        const res = await uploadDocument(file);
        setSelectedSource({ kind: 'document', id: res.document.id });
      } catch (err: unknown) {
        setActionError(
          err instanceof ApiError ? err.message : 'Failed to upload document.',
        );
      } finally {
        setUploadingDoc(false);
      }
      return;
    }

    setActionError('Unsupported file type. Use PDF, DOCX, PPTX, TXT, MD, or CSV.');
  };

  const hasAnySources = documents.length > 0 || datasets.length > 0;

  return (
    <div className="flex flex-col flex-1 h-full min-h-0 overflow-hidden">
      {/* Pane Header */}
      <div className="h-12 px-4 border-b border-[var(--color-border-subtle)] flex items-center justify-between gap-2 shrink-0">
        <div className="flex items-center gap-2 min-w-0">
          <FileText
            className="h-3.5 w-3.5 text-[var(--color-cyan)] shrink-0"
            strokeWidth={1.5}
          />
          <h2 className="text-xs font-medium tracking-wide uppercase text-[var(--color-ink-display)]">
            Sources
          </h2>
          <span className="font-mono text-[11px] text-[var(--color-ink-secondary)]">
            ({documents.length + datasets.length})
          </span>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {isPolling && (
            <span
              className="inline-flex items-center gap-1.5 font-mono text-[11px] text-[var(--color-accent)]"
              aria-live="polite"
            >
              <span className="h-1.5 w-1.5 rounded-full bg-[var(--color-accent)] animate-pulse" />
              <span>Syncing</span>
            </span>
          )}
          <button
            type="button"
            onClick={() => void refresh()}
            disabled={loading}
            aria-label="Refresh workspace sources"
            title="Refresh sources"
            className="p-1.5 rounded-lg text-[var(--color-ink-secondary)] hover:text-[var(--color-cyan)] disabled:opacity-50 transition-colors duration-150"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`}
              strokeWidth={1.5}
            />
          </button>
        </div>
      </div>

      {/* Hidden File Inputs (always mounted for drag/click uploads) */}
      <input
        ref={docInputRef}
        type="file"
        accept=".pdf,.docx,.pptx,.txt,.md"
        onChange={(e) => void handleDocUpload(e)}
        className="hidden"
        aria-label="Upload document file"
      />
      <input
        ref={csvInputRef}
        type="file"
        accept=".csv"
        onChange={(e) => void handleCsvUpload(e)}
        className="hidden"
        aria-label="Upload CSV dataset file"
      />

      {/* Compact Upload Bar when workspace has sources (or error banner) */}
      {(hasAnySources || actionError || error) && (
        <div className="p-3 border-b border-[var(--color-border-subtle)] space-y-2 shrink-0">
          {hasAnySources && (
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                disabled={uploadingDoc || !activeWorkspaceId}
                onClick={() => docInputRef.current?.click()}
                className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-[var(--color-accent)] hover:bg-[var(--color-accent-hover)] disabled:opacity-60 px-2.5 py-1.5 text-xs font-medium text-[var(--color-accent-ink)] transition-colors duration-150"
              >
                {uploadingDoc ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" strokeWidth={1.75} />
                ) : (
                  <Plus className="h-3.5 w-3.5" strokeWidth={1.75} />
                )}
                <span>{uploadingDoc ? 'Uploading...' : 'Document'}</span>
              </button>

              <button
                type="button"
                disabled={uploadingCsv || !activeWorkspaceId}
                onClick={() => csvInputRef.current?.click()}
                className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-[var(--color-border)] bg-[var(--color-bg-card)] hover:border-[var(--color-border-strong)] disabled:opacity-60 px-2.5 py-1.5 text-xs font-medium text-[var(--color-ink-display)] transition-colors duration-150"
              >
                {uploadingCsv ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" strokeWidth={1.5} />
                ) : (
                  <Database className="h-3.5 w-3.5 text-[var(--color-cyan)]" strokeWidth={1.5} />
                )}
                <span>{uploadingCsv ? 'Uploading...' : 'CSV'}</span>
              </button>
            </div>
          )}

          {(actionError || error) && (
            <div
              role="alert"
              className="flex items-start justify-between gap-2 rounded-lg border border-[var(--color-accent-border)] bg-[var(--color-accent-soft)] px-2.5 py-1.5 text-[11px] text-[var(--color-accent)]"
            >
              <span className="flex items-start gap-1.5 min-w-0">
                <AlertCircle
                  className="h-3.5 w-3.5 mt-0.5 shrink-0"
                  strokeWidth={1.75}
                />
                <span className="break-words">{actionError || error}</span>
              </span>
              {actionError && (
                <button
                  type="button"
                  onClick={() => setActionError(null)}
                  aria-label="Dismiss error"
                  className="p-0.5 shrink-0 hover:opacity-80"
                >
                  <X className="h-3 w-3" strokeWidth={1.5} />
                </button>
              )}
            </div>
          )}
        </div>
      )}

      {/* Categorized Source Lists or Single Empty Dropzone */}
      <div className="flex-1 min-h-0 overflow-y-auto p-3 space-y-5">
        {loading && !hasAnySources ? (
          <div className="py-12 flex items-center justify-center gap-2 font-mono text-xs text-[var(--color-ink-secondary)]">
            <Loader2 className="h-3.5 w-3.5 animate-spin text-[var(--color-cyan)]" />
            <span>Loading sources...</span>
          </div>
        ) : !hasAnySources ? (
          <div className="h-full flex items-center justify-center p-1">
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={(e) => void handleDropFiles(e)}
              className={`w-full rounded-xl border border-dashed p-5 text-center space-y-3.5 transition-colors duration-150 ${
                isDragging
                  ? 'border-[var(--color-cyan)] bg-[var(--color-bg-card-active)]'
                  : 'border-[var(--color-border)] bg-[var(--color-bg-card)]'
              }`}
            >
              <div className="mx-auto flex h-9 w-9 items-center justify-center rounded-full bg-[var(--color-bg-subtle)] text-[var(--color-cyan)]">
                <Upload className="h-4 w-4" strokeWidth={1.5} />
              </div>
              <div className="space-y-1">
                <p className="text-xs font-medium text-[var(--color-ink-display)]">
                  Drop PDF, DOCX, PPTX, MD, or CSV
                </p>
                <p className="text-[11px] text-[var(--color-ink-secondary)]">
                  Files stay isolated to this workspace.
                </p>
              </div>
              <div className="grid grid-cols-2 gap-2 pt-1">
                <button
                  type="button"
                  disabled={uploadingDoc || !activeWorkspaceId}
                  onClick={() => docInputRef.current?.click()}
                  className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-[var(--color-accent)] hover:bg-[var(--color-accent-hover)] disabled:opacity-60 px-2.5 py-1.5 text-xs font-medium text-[var(--color-accent-ink)] transition-colors duration-150"
                >
                  {uploadingDoc ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" strokeWidth={1.75} />
                  ) : (
                    <Plus className="h-3.5 w-3.5" strokeWidth={1.75} />
                  )}
                  <span>{uploadingDoc ? 'Uploading...' : 'Document'}</span>
                </button>

                <button
                  type="button"
                  disabled={uploadingCsv || !activeWorkspaceId}
                  onClick={() => csvInputRef.current?.click()}
                  className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-[var(--color-border)] bg-[var(--color-bg-canvas)]/70 hover:border-[var(--color-border-strong)] disabled:opacity-60 px-2.5 py-1.5 text-xs font-medium text-[var(--color-ink-display)] transition-colors duration-150"
                >
                  {uploadingCsv ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" strokeWidth={1.5} />
                  ) : (
                    <Database className="h-3.5 w-3.5 text-[var(--color-cyan)]" strokeWidth={1.5} />
                  )}
                  <span>{uploadingCsv ? 'Uploading...' : 'CSV'}</span>
                </button>
              </div>
            </div>
          </div>
        ) : (
          <>
        {/* Documents Section */}
        <section aria-labelledby="explorer-docs-heading">
          <div className="flex items-center justify-between mb-2 px-1">
            <h3
              id="explorer-docs-heading"
              className="font-mono text-[11px] uppercase tracking-wider text-[var(--color-ink-secondary)]"
            >
              Documents
            </h3>
            <span className="font-mono text-[11px] text-[var(--color-ink-secondary)]">
              {documents.length}
            </span>
          </div>

          {loading && documents.length === 0 ? (
            <p className="px-1 py-2 font-mono text-[11px] text-[var(--color-ink-secondary)]">
              Loading documents...
            </p>
          ) : documents.length === 0 ? (
            <div className="rounded-[var(--panel-radius)] border border-[var(--color-border)] bg-[var(--color-bg-canvas)]/55 px-3 py-2.5 text-xs text-[var(--color-ink-secondary)]">
              No documents yet. Upload PDF, DOCX, PPTX, TXT, or MD files.
            </div>
          ) : (
            <ul className="space-y-1.5">
              {documents.map((doc) => {
                const isSelected =
                  selectedSource?.kind === 'document' &&
                  selectedSource.id === doc.id;
                const job = jobsByDocId[doc.id];
                const isActive = isActiveIngestionStatus(doc.status);
                const isFailed = doc.status.trim().toLowerCase() === 'failed';
                const isConfirming =
                  confirmDelete?.kind === 'document' &&
                  confirmDelete.id === doc.id;
                const stageLabel = formatStageLabel(doc.status, job?.stage);

                return (
                  <li
                    key={doc.id}
                    className={`rounded-xl border transition-colors duration-150 ${
                      isSelected
                        ? 'border-[var(--color-border-strong)] bg-[var(--color-bg-card-active)]'
                        : 'border-[var(--color-border-subtle)] bg-[var(--color-bg-card)] hover:border-[var(--color-border-strong)]'
                    }`}
                  >
                    <div className="flex items-start gap-2 p-2.5">
                      <button
                        type="button"
                        onClick={() =>
                          setSelectedSource({ kind: 'document', id: doc.id })
                        }
                        className="flex-1 min-w-0 text-left space-y-1.5"
                      >
                        <div className="flex items-center gap-1.5 min-w-0">
                          <span className="shrink-0 rounded-full border border-[var(--color-border)] bg-[var(--color-bg-canvas)]/70 px-2 py-0.5 font-mono text-[10px] uppercase text-[var(--color-cyan)]">
                            {doc.file_type}
                          </span>
                          <span className="truncate text-xs font-medium text-[var(--color-ink-display)]">
                            {doc.filename}
                          </span>
                        </div>

                        <div className="flex items-center justify-between gap-2">
                          <span className="font-mono text-[10px] text-[var(--color-ink-secondary)]">
                            {formatBytes(doc.file_size_bytes)}
                          </span>

                          <span
                            className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 font-mono text-[10px] ${
                              isFailed
                                ? 'border border-[var(--color-accent-border)] bg-[var(--color-accent-soft)] text-[var(--color-accent)]'
                                : isActive
                                  ? 'border border-[var(--color-accent-border)] text-[var(--color-accent)]'
                                  : 'border border-[var(--color-border)] text-[var(--color-cyan)]'
                            }`}
                          >
                            {isActive && (
                              <span className="h-1.5 w-1.5 rounded-full bg-[var(--color-accent)] animate-pulse" />
                            )}
                            <span>{stageLabel}</span>
                          </span>
                        </div>
                      </button>

                      {!isConfirming && (
                        <button
                          type="button"
                          onClick={() =>
                            setConfirmDelete({ kind: 'document', id: doc.id })
                          }
                          aria-label={`Delete document ${doc.filename}`}
                          className="p-1 rounded-[2px] text-[var(--color-ink-secondary)] hover:text-[var(--color-accent)] transition-colors duration-150 shrink-0"
                        >
                          <Trash2 className="h-3.5 w-3.5" strokeWidth={1.5} />
                        </button>
                      )}
                    </div>

                    {isFailed && job?.error_message && (
                      <div className="px-2.5 pb-2 text-[11px] leading-snug text-[var(--color-accent)] border-t border-[var(--color-accent-border)]/40 pt-1.5">
                        {job.error_message}
                      </div>
                    )}

                    {isConfirming && (
                      <div className="px-2.5 pb-2.5 pt-1.5 border-t border-[var(--color-border)] flex items-center justify-between gap-2">
                        <span className="font-mono text-[10px] text-[var(--color-ink-primary)]">
                          Delete source?
                        </span>
                        <div className="flex items-center gap-1.5">
                          <button
                            type="button"
                            disabled={deletingId === doc.id}
                            onClick={() => setConfirmDelete(null)}
                            className="px-2 py-0.5 rounded-[2px] border border-[var(--color-border)] font-mono text-[10px] text-[var(--color-ink-secondary)] hover:text-[var(--color-ink-display)]"
                          >
                            Cancel
                          </button>
                          <button
                            type="button"
                            disabled={deletingId === doc.id}
                            onClick={() =>
                              void handleConfirmDelete('document', doc.id)
                            }
                            className="px-2 py-0.5 rounded-[2px] bg-[var(--color-accent)] hover:bg-[var(--color-accent-hover)] font-mono text-[10px] font-medium text-[var(--color-accent-ink)] disabled:opacity-60"
                          >
                            {deletingId === doc.id ? 'Deleting' : 'Delete'}
                          </button>
                        </div>
                      </div>
                    )}
                  </li>
                );
              })}
            </ul>
          )}
        </section>

        {/* CSV Datasets Section */}
        <section aria-labelledby="explorer-csv-heading">
          <div className="flex items-center justify-between mb-2 px-1">
            <h3
              id="explorer-csv-heading"
              className="font-mono text-[11px] uppercase tracking-wider text-[var(--color-ink-secondary)]"
            >
              CSV Datasets
            </h3>
            <span className="font-mono text-[11px] text-[var(--color-ink-secondary)]">
              {datasets.length}
            </span>
          </div>

          {loading && datasets.length === 0 ? (
            <p className="px-1 py-2 font-mono text-[11px] text-[var(--color-ink-secondary)]">
              Loading datasets...
            </p>
          ) : datasets.length === 0 ? (
            <div className="rounded-[var(--panel-radius)] border border-[var(--color-border)] bg-[var(--color-bg-canvas)]/55 px-3 py-2.5 text-xs text-[var(--color-ink-secondary)]">
              No CSV datasets yet. Upload a .csv file for DuckDB analytics.
            </div>
          ) : (
            <ul className="space-y-1.5">
              {datasets.map((ds) => {
                const isSelected =
                  selectedSource?.kind === 'dataset' &&
                  selectedSource.id === ds.id;
                const isExpanded = Boolean(expandedDatasetIds[ds.id]);
                const isConfirming =
                  confirmDelete?.kind === 'dataset' &&
                  confirmDelete.id === ds.id;

                return (
                  <li
                    key={ds.id}
                    className={`rounded-xl border transition-colors duration-150 ${
                      isSelected
                        ? 'border-[var(--color-border-strong)] bg-[var(--color-bg-card-active)]'
                        : 'border-[var(--color-border-subtle)] bg-[var(--color-bg-card)] hover:border-[var(--color-border-strong)]'
                    }`}
                  >
                    <div className="flex items-start gap-1.5 p-2.5">
                      <button
                        type="button"
                        onClick={() => toggleDatasetSchema(ds.id)}
                        aria-expanded={isExpanded}
                        aria-label={`Toggle schema for ${ds.name}`}
                        className="mt-0.5 p-0.5 rounded-[2px] text-[var(--color-ink-secondary)] hover:text-[var(--color-cyan)] shrink-0"
                      >
                        {isExpanded ? (
                          <ChevronDown className="h-3.5 w-3.5" strokeWidth={1.5} />
                        ) : (
                          <ChevronRight className="h-3.5 w-3.5" strokeWidth={1.5} />
                        )}
                      </button>

                      <button
                        type="button"
                        onClick={() =>
                          setSelectedSource({ kind: 'dataset', id: ds.id })
                        }
                        className="flex-1 min-w-0 text-left space-y-1.5"
                      >
                        <div className="flex items-center gap-1.5 min-w-0">
                          <span className="shrink-0 rounded-[2px] border border-[var(--color-border-strong)] bg-[var(--color-bg-elevated)] px-1.5 py-0.5 font-mono text-[10px] uppercase text-[var(--color-cyan)]">
                            CSV
                          </span>
                          <span className="truncate text-xs font-medium text-[var(--color-ink-display)]">
                            {ds.name}
                          </span>
                        </div>

                        <div className="flex items-center justify-between gap-2 font-mono text-[10px] text-[var(--color-ink-secondary)]">
                          <span>
                            {ds.row_count.toLocaleString()} × {ds.column_count}
                          </span>
                          <span>{formatBytes(ds.file_size_bytes)}</span>
                        </div>
                      </button>

                      {!isConfirming && (
                        <button
                          type="button"
                          onClick={() =>
                            setConfirmDelete({ kind: 'dataset', id: ds.id })
                          }
                          aria-label={`Delete dataset ${ds.name}`}
                          className="p-1 rounded-[2px] text-[var(--color-ink-secondary)] hover:text-[var(--color-accent)] transition-colors duration-150 shrink-0"
                        >
                          <Trash2 className="h-3.5 w-3.5" strokeWidth={1.5} />
                        </button>
                      )}
                    </div>

                    {isExpanded && ds.columns_schema.length > 0 && (
                      <div className="border-t border-[var(--color-border)] px-2.5 py-2 space-y-1 bg-[var(--color-bg-canvas)]/70">
                        {ds.columns_schema.map((col) => (
                          <div
                            key={col.name}
                            className="flex items-center justify-between gap-2 font-mono text-[10px]"
                          >
                            <span className="truncate text-[var(--color-ink-primary)]">
                              {col.name}
                            </span>
                            <span className="shrink-0 text-[var(--color-ink-secondary)]">
                              {col.logical_type}
                            </span>
                          </div>
                        ))}
                      </div>
                    )}

                    {isConfirming && (
                      <div className="px-2.5 pb-2.5 pt-1.5 border-t border-[var(--color-border)] flex items-center justify-between gap-2">
                        <span className="font-mono text-[10px] text-[var(--color-ink-primary)]">
                          Delete dataset?
                        </span>
                        <div className="flex items-center gap-1.5">
                          <button
                            type="button"
                            disabled={deletingId === ds.id}
                            onClick={() => setConfirmDelete(null)}
                            className="px-2 py-0.5 rounded-[2px] border border-[var(--color-border)] font-mono text-[10px] text-[var(--color-ink-secondary)] hover:text-[var(--color-ink-display)]"
                          >
                            Cancel
                          </button>
                          <button
                            type="button"
                            disabled={deletingId === ds.id}
                            onClick={() =>
                              void handleConfirmDelete('dataset', ds.id)
                            }
                            className="px-2 py-0.5 rounded-[2px] bg-[var(--color-accent)] hover:bg-[var(--color-accent-hover)] font-mono text-[10px] font-medium text-[var(--color-accent-ink)] disabled:opacity-60"
                          >
                            {deletingId === ds.id ? 'Deleting' : 'Delete'}
                          </button>
                        </div>
                      </div>
                    )}
                  </li>
                );
              })}
            </ul>
          )}
        </section>
          </>
        )}
      </div>
    </div>
  );
}
