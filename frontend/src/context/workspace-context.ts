import { createContext } from 'react';
import type { CitationResponse, WorkspaceResponse } from '../types/api';

export type SelectedSource = {
  kind: 'document' | 'dataset';
  id: string;
} | null;

export interface WorkspaceContextValue {
  workspaces: WorkspaceResponse[];
  loading: boolean;
  error: string | null;
  activeWorkspaceId: string | null;
  activeWorkspace: WorkspaceResponse | null;
  selectedSource: SelectedSource;
  selectedCitation: CitationResponse | null;
  isSourcesOpen: boolean;
  isEvidenceOpen: boolean;
  setActiveWorkspaceId: (workspaceId: string | null) => void;
  setSelectedSource: (source: SelectedSource) => void;
  selectCitation: (citation: CitationResponse | null) => void;
  toggleSources: () => void;
  setSourcesOpen: (open: boolean) => void;
  toggleEvidence: () => void;
  setEvidenceOpen: (open: boolean) => void;
  refreshWorkspaces: () => Promise<void>;
  createWorkspace: (
    name: string,
    description?: string | null,
  ) => Promise<WorkspaceResponse>;
  deleteWorkspace: (workspaceId: string) => Promise<void>;
}

export const WorkspaceContext = createContext<
  WorkspaceContextValue | undefined
>(undefined);
