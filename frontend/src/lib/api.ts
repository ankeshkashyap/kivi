import type {
  ChatRequest,
  ChatResponse,
  ConversationCreate,
  ConversationDetailResponse,
  ConversationResponse,
  CsvDatasetResponse,
  CsvQueryRequest,
  CsvQueryResponse,
  DocumentChunkResponse,
  DocumentResponse,
  DocumentUploadResponse,
  DocumentVisualResponse,
  IngestionJobResponse,
  TokenResponse,
  UserResponse,
  WorkspaceCreate,
  WorkspaceResponse,
} from '../types/api';

const DEFAULT_API_BASE_URL = 'http://127.0.0.1:8000';

export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL?.trim() || DEFAULT_API_BASE_URL
).replace(/\/+$/, '');

export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

let authToken: string | null = null;
let unauthorizedHandler: (() => void) | null = null;

export function setApiToken(token: string | null): void {
  authToken = token;
}

export function setUnauthorizedHandler(handler: (() => void) | null): void {
  unauthorizedHandler = handler;
}

interface ValidationIssue {
  msg?: string;
}

function parseErrorDetail(body: unknown, fallback: string): string {
  if (!body || typeof body !== 'object') {
    return fallback;
  }
  const detail = (body as { detail?: unknown }).detail;
  if (typeof detail === 'string' && detail.trim()) {
    return detail;
  }
  if (Array.isArray(detail) && detail.length > 0) {
    const first = detail[0] as ValidationIssue;
    if (first && typeof first.msg === 'string' && first.msg.trim()) {
      return first.msg;
    }
  }
  return fallback;
}

async function request<T>(
  path: string,
  options: RequestInit = {},
  skipUnauthorizedCallback = false,
): Promise<T> {
  const headers = new Headers(options.headers);
  if (authToken && !headers.has('Authorization')) {
    headers.set('Authorization', `Bearer ${authToken}`);
  }
  if (
    options.body &&
    !(options.body instanceof FormData) &&
    !headers.has('Content-Type')
  ) {
    headers.set('Content-Type', 'application/json');
  }

  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...options,
      headers,
    });
  } catch {
    throw new ApiError(
      'Unable to reach Kivi backend. Ensure the API server is running.',
      0,
    );
  }

  if (response.status === 401 && !skipUnauthorizedCallback && unauthorizedHandler) {
    unauthorizedHandler();
  }

  if (response.status === 204) {
    return undefined as T;
  }

  let parsedBody: unknown = null;
  const contentType = response.headers.get('content-type') || '';
  if (contentType.includes('application/json')) {
    try {
      parsedBody = await response.json();
    } catch {
      parsedBody = null;
    }
  }

  if (!response.ok) {
    const message = parseErrorDetail(
      parsedBody,
      `Request failed with status ${response.status}`,
    );
    throw new ApiError(message, response.status);
  }

  return parsedBody as T;
}

async function requestBlob(path: string, signal?: AbortSignal): Promise<Blob> {
  const headers = new Headers();
  if (authToken) {
    headers.set('Authorization', `Bearer ${authToken}`);
  }

  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      method: 'GET',
      headers,
      signal,
    });
  } catch (err: unknown) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw err;
    }
    throw new ApiError(
      'Unable to reach Kivi backend. Ensure the API server is running.',
      0,
    );
  }

  if (response.status === 401 && unauthorizedHandler) {
    unauthorizedHandler();
  }

  if (!response.ok) {
    let parsedBody: unknown = null;
    const contentType = response.headers.get('content-type') || '';
    if (contentType.includes('application/json')) {
      try {
        parsedBody = await response.json();
      } catch {
        parsedBody = null;
      }
    }
    const message = parseErrorDetail(
      parsedBody,
      `Request failed with status ${response.status}`,
    );
    throw new ApiError(message, response.status);
  }

  return response.blob();
}

export const api = {
  auth: {
    register(email: string, password: string): Promise<UserResponse> {
      return request<UserResponse>(
        '/auth/register',
        {
          method: 'POST',
          body: JSON.stringify({ email, password }),
        },
        true,
      );
    },
    login(email: string, password: string): Promise<TokenResponse> {
      return request<TokenResponse>(
        '/auth/login',
        {
          method: 'POST',
          body: JSON.stringify({ email, password }),
        },
        true,
      );
    },
    googleLoginUrl(): string {
      const explicitBase = import.meta.env.VITE_API_BASE_URL?.trim();
      if (explicitBase) {
        return `${explicitBase.replace(/\/+$/, '')}/auth/google/login`;
      }
      if (
        typeof window !== 'undefined' &&
        window.location.hostname === 'localhost'
      ) {
        return 'http://localhost:8000/auth/google/login';
      }
      return `${API_BASE_URL}/auth/google/login`;
    },
  },

  workspaces: {
    list(): Promise<WorkspaceResponse[]> {
      return request<WorkspaceResponse[]>('/workspaces');
    },
    create(payload: WorkspaceCreate): Promise<WorkspaceResponse> {
      return request<WorkspaceResponse>('/workspaces', {
        method: 'POST',
        body: JSON.stringify(payload),
      });
    },
    delete(workspaceId: string): Promise<void> {
      return request<void>(`/workspaces/${workspaceId}`, {
        method: 'DELETE',
      });
    },
  },

  documents: {
    list(workspaceId: string, signal?: AbortSignal): Promise<DocumentResponse[]> {
      return request<DocumentResponse[]>(
        `/workspaces/${workspaceId}/documents`,
        { signal },
      );
    },
    upload(workspaceId: string, file: File): Promise<DocumentUploadResponse> {
      const formData = new FormData();
      formData.append('file', file);
      return request<DocumentUploadResponse>(
        `/workspaces/${workspaceId}/documents`,
        {
          method: 'POST',
          body: formData,
        },
      );
    },
    getJob(
      workspaceId: string,
      jobId: string,
      signal?: AbortSignal,
    ): Promise<IngestionJobResponse> {
      return request<IngestionJobResponse>(
        `/workspaces/${workspaceId}/jobs/${jobId}`,
        { signal },
      );
    },
    listChunks(
      workspaceId: string,
      documentId: string,
      signal?: AbortSignal,
    ): Promise<DocumentChunkResponse[]> {
      return request<DocumentChunkResponse[]>(
        `/workspaces/${workspaceId}/documents/${documentId}/chunks`,
        { signal },
      );
    },
    getFileBlob(
      workspaceId: string,
      documentId: string,
      signal?: AbortSignal,
    ): Promise<Blob> {
      return requestBlob(
        `/workspaces/${workspaceId}/documents/${documentId}/file`,
        signal,
      );
    },
    listVisuals(
      workspaceId: string,
      documentId: string,
      signal?: AbortSignal,
    ): Promise<DocumentVisualResponse[]> {
      return request<DocumentVisualResponse[]>(
        `/workspaces/${workspaceId}/documents/${documentId}/visuals`,
        { signal },
      );
    },
    getVisualImageBlob(
      workspaceId: string,
      documentId: string,
      visualId: string,
      signal?: AbortSignal,
    ): Promise<Blob> {
      return requestBlob(
        `/workspaces/${workspaceId}/documents/${documentId}/visuals/${visualId}/image`,
        signal,
      );
    },
    delete(workspaceId: string, documentId: string): Promise<void> {
      return request<void>(
        `/workspaces/${workspaceId}/documents/${documentId}`,
        { method: 'DELETE' },
      );
    },
  },

  datasets: {
    list(
      workspaceId: string,
      signal?: AbortSignal,
    ): Promise<CsvDatasetResponse[]> {
      return request<CsvDatasetResponse[]>(
        `/workspaces/${workspaceId}/datasets`,
        { signal },
      );
    },
    upload(workspaceId: string, file: File): Promise<CsvDatasetResponse> {
      const formData = new FormData();
      formData.append('file', file);
      return request<CsvDatasetResponse>(
        `/workspaces/${workspaceId}/datasets/upload`,
        {
          method: 'POST',
          body: formData,
        },
      );
    },
    get(
      workspaceId: string,
      datasetId: string,
      signal?: AbortSignal,
    ): Promise<CsvDatasetResponse> {
      return request<CsvDatasetResponse>(
        `/workspaces/${workspaceId}/datasets/${datasetId}`,
        { signal },
      );
    },
    delete(workspaceId: string, datasetId: string): Promise<void> {
      return request<void>(
        `/workspaces/${workspaceId}/datasets/${datasetId}`,
        { method: 'DELETE' },
      );
    },
    query(
      workspaceId: string,
      datasetId: string,
      payload: CsvQueryRequest,
      signal?: AbortSignal,
    ): Promise<CsvQueryResponse> {
      return request<CsvQueryResponse>(
        `/workspaces/${workspaceId}/datasets/${datasetId}/query`,
        {
          method: 'POST',
          body: JSON.stringify(payload),
          signal,
        },
      );
    },
  },

  conversations: {
    list(
      workspaceId: string,
      signal?: AbortSignal,
    ): Promise<ConversationResponse[]> {
      return request<ConversationResponse[]>(
        `/workspaces/${workspaceId}/conversations`,
        { signal },
      );
    },
    create(
      workspaceId: string,
      payload: ConversationCreate = {},
    ): Promise<ConversationResponse> {
      return request<ConversationResponse>(
        `/workspaces/${workspaceId}/conversations`,
        {
          method: 'POST',
          body: JSON.stringify(payload),
        },
      );
    },
    get(
      workspaceId: string,
      conversationId: string,
      signal?: AbortSignal,
    ): Promise<ConversationDetailResponse> {
      return request<ConversationDetailResponse>(
        `/workspaces/${workspaceId}/conversations/${conversationId}`,
        { signal },
      );
    },
    delete(workspaceId: string, conversationId: string): Promise<void> {
      return request<void>(
        `/workspaces/${workspaceId}/conversations/${conversationId}`,
        { method: 'DELETE' },
      );
    },
    sendMessage(
      workspaceId: string,
      conversationId: string,
      payload: ChatRequest,
      signal?: AbortSignal,
    ): Promise<ChatResponse> {
      return request<ChatResponse>(
        `/workspaces/${workspaceId}/conversations/${conversationId}/messages`,
        {
          method: 'POST',
          body: JSON.stringify(payload),
          signal,
        },
      );
    },
  },
};
