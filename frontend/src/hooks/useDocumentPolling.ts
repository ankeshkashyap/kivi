import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { api, ApiError } from '../lib/api';
import type {
  CsvDatasetResponse,
  DocumentResponse,
  DocumentUploadResponse,
  IngestionJobResponse,
} from '../types/api';

const POLL_INTERVAL_MS = 3000;

const ACTIVE_INGESTION_STATUSES = new Set([
  'pending',
  'queued',
  'uploaded',
  'processing',
  'extracting',
  'ocr_processing',
  'visual_analysis',
  'chunking',
  'embedding',
  'indexing',
]);

export function isActiveIngestionStatus(status: string): boolean {
  return ACTIVE_INGESTION_STATUSES.has(status.trim().toLowerCase());
}

function isAbortError(err: unknown): boolean {
  return err instanceof DOMException && err.name === 'AbortError';
}

export interface UseDocumentPollingResult {
  documents: DocumentResponse[];
  datasets: CsvDatasetResponse[];
  jobsByDocId: Record<string, IngestionJobResponse>;
  loading: boolean;
  error: string | null;
  isPolling: boolean;
  refresh: () => Promise<void>;
  uploadDocument: (file: File) => Promise<DocumentUploadResponse>;
  deleteDocument: (documentId: string) => Promise<void>;
  uploadDataset: (file: File) => Promise<CsvDatasetResponse>;
  deleteDataset: (datasetId: string) => Promise<void>;
}

export function useDocumentPolling(
  workspaceId: string | null,
): UseDocumentPollingResult {
  const [documents, setDocuments] = useState<DocumentResponse[]>([]);
  const [datasets, setDatasets] = useState<CsvDatasetResponse[]>([]);
  const [jobsByDocId, setJobsByDocId] = useState<
    Record<string, IngestionJobResponse>
  >({});
  const [loading, setLoading] = useState<boolean>(() => Boolean(workspaceId));
  const [error, setError] = useState<string | null>(null);

  const workspaceIdRef = useRef<string | null>(workspaceId);
  const jobsRef = useRef<Record<string, IngestionJobResponse>>(jobsByDocId);
  const seqRef = useRef(0);

  useEffect(() => {
    workspaceIdRef.current = workspaceId;
  }, [workspaceId]);

  useEffect(() => {
    jobsRef.current = jobsByDocId;
  }, [jobsByDocId]);

  // Initial fetch whenever workspaceId changes
  useEffect(() => {
    if (!workspaceId) {
      return;
    }

    const controller = new AbortController();
    const seq = ++seqRef.current;

    Promise.all([
      api.documents.list(workspaceId, controller.signal),
      api.datasets.list(workspaceId, controller.signal),
    ])
      .then(([docs, csvs]) => {
        if (
          controller.signal.aborted ||
          workspaceIdRef.current !== workspaceId ||
          seq !== seqRef.current
        ) {
          return;
        }
        setDocuments(docs);
        setDatasets(csvs);
        setError(null);
      })
      .catch((err: unknown) => {
        if (
          isAbortError(err) ||
          controller.signal.aborted ||
          workspaceIdRef.current !== workspaceId ||
          seq !== seqRef.current
        ) {
          return;
        }
        if (err instanceof ApiError) {
          setError(err.message);
        } else {
          setError('Unable to load workspace sources.');
        }
      })
      .finally(() => {
        if (
          !controller.signal.aborted &&
          workspaceIdRef.current === workspaceId &&
          seq === seqRef.current
        ) {
          setLoading(false);
        }
      });

    return () => {
      controller.abort();
    };
  }, [workspaceId]);

  const isPolling = useMemo(
    () =>
      Boolean(workspaceId) &&
      documents.some((doc) => isActiveIngestionStatus(doc.status)),
    [workspaceId, documents],
  );

  // Conditional 3000ms polling only while at least one document has an active non-terminal status
  useEffect(() => {
    if (!workspaceId || !isPolling) {
      return;
    }

    const controller = new AbortController();
    let inFlight = false;

    const pollOnce = async () => {
      if (inFlight || controller.signal.aborted) return;
      inFlight = true;
      try {
        const docs = await api.documents.list(workspaceId, controller.signal);
        if (
          controller.signal.aborted ||
          workspaceIdRef.current !== workspaceId
        ) {
          return;
        }
        setDocuments(docs);

        // Refresh stage / error_message for tracked jobs belonging to active or just-finished docs
        const trackedJobIds = docs
          .map((doc) => jobsRef.current[doc.id])
          .filter(
            (job): job is IngestionJobResponse =>
              Boolean(job) &&
              (isActiveIngestionStatus(job.status) ||
                docs.some(
                  (d) =>
                    d.id === job.document_id &&
                    d.status.toLowerCase() === 'failed' &&
                    !job.error_message,
                )),
          );

        if (trackedJobIds.length > 0) {
          const jobUpdates = await Promise.all(
            trackedJobIds.map((job) =>
              api.documents
                .getJob(workspaceId, job.id, controller.signal)
                .catch(() => null),
            ),
          );
          if (
            !controller.signal.aborted &&
            workspaceIdRef.current === workspaceId
          ) {
            setJobsByDocId((prev) => {
              const next = { ...prev };
              for (const updated of jobUpdates) {
                if (updated) {
                  next[updated.document_id] = updated;
                }
              }
              return next;
            });
          }
        }
      } catch (err: unknown) {
        if (!isAbortError(err) && workspaceIdRef.current === workspaceId) {
          if (err instanceof ApiError) {
            setError(err.message);
          }
        }
      } finally {
        inFlight = false;
      }
    };

    const timerId = window.setInterval(() => {
      void pollOnce();
    }, POLL_INTERVAL_MS);

    return () => {
      window.clearInterval(timerId);
      controller.abort();
    };
  }, [workspaceId, isPolling]);

  const refresh = useCallback(async () => {
    if (!workspaceId) {
      setDocuments([]);
      setDatasets([]);
      setJobsByDocId({});
      setError(null);
      setLoading(false);
      return;
    }

    const seq = ++seqRef.current;
    setLoading(true);
    setError(null);

    try {
      const [docs, csvs] = await Promise.all([
        api.documents.list(workspaceId),
        api.datasets.list(workspaceId),
      ]);
      if (workspaceIdRef.current !== workspaceId || seq !== seqRef.current) {
        return;
      }
      setDocuments(docs);
      setDatasets(csvs);
    } catch (err: unknown) {
      if (workspaceIdRef.current !== workspaceId || seq !== seqRef.current) {
        return;
      }
      if (err instanceof ApiError) {
        setError(err.message);
      } else {
        setError('Unable to load workspace sources.');
      }
    } finally {
      if (workspaceIdRef.current === workspaceId && seq === seqRef.current) {
        setLoading(false);
      }
    }
  }, [workspaceId]);

  const uploadDocument = useCallback(
    async (file: File): Promise<DocumentUploadResponse> => {
      if (!workspaceId) {
        throw new ApiError('No active workspace selected.', 400);
      }
      const res = await api.documents.upload(workspaceId, file);
      if (workspaceIdRef.current === workspaceId) {
        setDocuments((prev) => [
          res.document,
          ...prev.filter((d) => d.id !== res.document.id),
        ]);
        setJobsByDocId((prev) => ({
          ...prev,
          [res.document.id]: res.job,
        }));
      }
      return res;
    },
    [workspaceId],
  );

  const deleteDocument = useCallback(
    async (documentId: string): Promise<void> => {
      if (!workspaceId) {
        throw new ApiError('No active workspace selected.', 400);
      }
      await api.documents.delete(workspaceId, documentId);
      if (workspaceIdRef.current === workspaceId) {
        setDocuments((prev) => prev.filter((doc) => doc.id !== documentId));
        setJobsByDocId((prev) => {
          const next = { ...prev };
          delete next[documentId];
          return next;
        });
      }
    },
    [workspaceId],
  );

  const uploadDataset = useCallback(
    async (file: File): Promise<CsvDatasetResponse> => {
      if (!workspaceId) {
        throw new ApiError('No active workspace selected.', 400);
      }
      const created = await api.datasets.upload(workspaceId, file);
      if (workspaceIdRef.current === workspaceId) {
        setDatasets((prev) => [
          created,
          ...prev.filter((ds) => ds.id !== created.id),
        ]);
      }
      return created;
    },
    [workspaceId],
  );

  const deleteDataset = useCallback(
    async (datasetId: string): Promise<void> => {
      if (!workspaceId) {
        throw new ApiError('No active workspace selected.', 400);
      }
      await api.datasets.delete(workspaceId, datasetId);
      if (workspaceIdRef.current === workspaceId) {
        setDatasets((prev) => prev.filter((ds) => ds.id !== datasetId));
      }
    },
    [workspaceId],
  );

  return {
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
  };
}
