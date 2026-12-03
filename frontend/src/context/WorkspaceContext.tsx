import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react';
import { useAuth } from '../hooks/useAuth';
import { api, ApiError } from '../lib/api';
import type { CitationResponse, WorkspaceResponse } from '../types/api';
import {
  WorkspaceContext,
  type SelectedSource,
  type WorkspaceContextValue,
} from './workspace-context';

const WORKSPACE_STORAGE_PREFIX = 'kivi_active_workspace:';

function storageKeyForUser(email: string): string {
  return `${WORKSPACE_STORAGE_PREFIX}${email.trim().toLowerCase()}`;
}

export function WorkspaceProvider({ children }: { children: ReactNode }) {
  const { user, isAuthenticated } = useAuth();
  const userEmail = user?.email ?? null;

  const [workspaces, setWorkspaces] = useState<WorkspaceResponse[]>([]);
  const [loading, setLoading] = useState<boolean>(() =>
    Boolean(isAuthenticated && userEmail),
  );
  const [error, setError] = useState<string | null>(null);
  const [activeWorkspaceId, setActiveWorkspaceIdState] = useState<
    string | null
  >(null);
  const [selectedSource, setSelectedSource] = useState<SelectedSource>(null);
  const [selectedCitation, setSelectedCitation] =
    useState<CitationResponse | null>(null);
  const [isSourcesOpen, setIsSourcesOpen] = useState<boolean>(true);
  const [isEvidenceOpen, setIsEvidenceOpen] = useState<boolean>(false);

  const fetchSeqRef = useRef(0);
  const activeIdRef = useRef<string | null>(null);

  useEffect(() => {
    activeIdRef.current = activeWorkspaceId;
  }, [activeWorkspaceId]);

  const persistWorkspaceId = useCallback(
    (email: string | null, workspaceId: string | null) => {
      if (!email) return;
      const key = storageKeyForUser(email);
      if (workspaceId) {
        localStorage.setItem(key, workspaceId);
      } else {
        localStorage.removeItem(key);
      }
    },
    [],
  );

  const applyFetchedWorkspaces = useCallback(
    (email: string, list: WorkspaceResponse[]) => {
      setWorkspaces(list);
      const savedId = localStorage.getItem(storageKeyForUser(email));
      const nextId =
        (savedId && list.some((ws) => ws.id === savedId) ? savedId : null) ??
        list[0]?.id ??
        null;

      if (activeIdRef.current !== nextId) {
        setSelectedSource(null);
        setSelectedCitation(null);
      }
      setActiveWorkspaceIdState(nextId);
      persistWorkspaceId(email, nextId);
    },
    [persistWorkspaceId],
  );

  useEffect(() => {
    if (!isAuthenticated || !userEmail) {
      return;
    }

    let active = true;
    const seq = ++fetchSeqRef.current;

    api.workspaces
      .list()
      .then((list) => {
        if (!active || seq !== fetchSeqRef.current) return;
        setError(null);
        applyFetchedWorkspaces(userEmail, list);
      })
      .catch((err: unknown) => {
        if (!active || seq !== fetchSeqRef.current) return;
        if (err instanceof ApiError) {
          setError(err.message);
        } else {
          setError('Unable to load workspaces.');
        }
      })
      .finally(() => {
        if (active && seq === fetchSeqRef.current) {
          setLoading(false);
        }
      });

    return () => {
      active = false;
    };
  }, [isAuthenticated, userEmail, applyFetchedWorkspaces]);

  const refreshWorkspaces = useCallback(async () => {
    if (!isAuthenticated || !userEmail) {
      setWorkspaces([]);
      setActiveWorkspaceIdState(null);
      setSelectedSource(null);
      setSelectedCitation(null);
      setError(null);
      setLoading(false);
      return;
    }

    const seq = ++fetchSeqRef.current;
    setLoading(true);
    setError(null);

    try {
      const list = await api.workspaces.list();
      if (seq !== fetchSeqRef.current) return;
      applyFetchedWorkspaces(userEmail, list);
    } catch (err: unknown) {
      if (seq !== fetchSeqRef.current) return;
      if (err instanceof ApiError) {
        setError(err.message);
      } else {
        setError('Unable to load workspaces.');
      }
    } finally {
      if (seq === fetchSeqRef.current) {
        setLoading(false);
      }
    }
  }, [isAuthenticated, userEmail, applyFetchedWorkspaces]);

  const setActiveWorkspaceId = useCallback(
    (workspaceId: string | null) => {
      if (activeIdRef.current !== workspaceId) {
        setSelectedSource(null);
        setSelectedCitation(null);
      }
      setActiveWorkspaceIdState(workspaceId);
      persistWorkspaceId(userEmail, workspaceId);
    },
    [userEmail, persistWorkspaceId],
  );

  const selectSource = useCallback((source: SelectedSource) => {
    setSelectedSource(source);
    if (source !== null) {
      setSelectedCitation(null);
      setIsEvidenceOpen(true);
    }
  }, []);

  const selectCitation = useCallback((citation: CitationResponse | null) => {
    setSelectedCitation(citation);
    if (citation !== null) {
      setIsEvidenceOpen(true);
    }
  }, []);

  const createWorkspace = useCallback(
    async (
      name: string,
      description?: string | null,
    ): Promise<WorkspaceResponse> => {
      const trimmedName = name.trim();
      const trimmedDesc = description?.trim() || null;
      const created = await api.workspaces.create({
        name: trimmedName,
        description: trimmedDesc,
      });
      setWorkspaces((prev) => [...prev, created]);
      setActiveWorkspaceIdState(created.id);
      setSelectedSource(null);
      setSelectedCitation(null);
      persistWorkspaceId(userEmail, created.id);
      return created;
    },
    [userEmail, persistWorkspaceId],
  );

  const deleteWorkspace = useCallback(
    async (workspaceId: string): Promise<void> => {
      await api.workspaces.delete(workspaceId);
      const remaining = workspaces.filter((ws) => ws.id !== workspaceId);
      setWorkspaces(remaining);
      if (activeIdRef.current === workspaceId) {
        const nextId = remaining[0]?.id ?? null;
        setActiveWorkspaceIdState(nextId);
        setSelectedSource(null);
        setSelectedCitation(null);
        persistWorkspaceId(userEmail, nextId);
      }
    },
    [workspaces, userEmail, persistWorkspaceId],
  );

  const toggleSources = useCallback(() => {
    setIsSourcesOpen((prev) => !prev);
  }, []);

  const toggleEvidence = useCallback(() => {
    setIsEvidenceOpen((prev) => !prev);
  }, []);

  const activeWorkspace = useMemo(
    () => workspaces.find((ws) => ws.id === activeWorkspaceId) ?? null,
    [workspaces, activeWorkspaceId],
  );

  const value = useMemo<WorkspaceContextValue>(
    () => ({
      workspaces,
      loading,
      error,
      activeWorkspaceId,
      activeWorkspace,
      selectedSource,
      selectedCitation,
      isSourcesOpen,
      isEvidenceOpen,
      setActiveWorkspaceId,
      setSelectedSource: selectSource,
      selectCitation,
      toggleSources,
      setSourcesOpen: setIsSourcesOpen,
      toggleEvidence,
      setEvidenceOpen: setIsEvidenceOpen,
      refreshWorkspaces,
      createWorkspace,
      deleteWorkspace,
    }),
    [
      workspaces,
      loading,
      error,
      activeWorkspaceId,
      activeWorkspace,
      selectedSource,
      selectedCitation,
      isSourcesOpen,
      isEvidenceOpen,
      setActiveWorkspaceId,
      selectSource,
      selectCitation,
      toggleSources,
      toggleEvidence,
      refreshWorkspaces,
      createWorkspace,
      deleteWorkspace,
    ],
  );

  return (
    <WorkspaceContext.Provider value={value}>
      {children}
    </WorkspaceContext.Provider>
  );
}
