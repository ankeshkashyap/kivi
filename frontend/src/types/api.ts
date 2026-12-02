export interface UserResponse {
  id: string;
  email: string;
  is_active: boolean;
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
  expires_in: number;
}

export interface WorkspaceCreate {
  name: string;
  description?: string | null;
}

export interface WorkspaceResponse {
  id: string;
  name: string;
  description: string | null;
  owner_id: string;
  created_at: string;
  updated_at: string;
}

export type IngestionStatus =
  | 'pending'
  | 'queued'
  | 'uploaded'
  | 'processing'
  | 'extracting'
  | 'ocr_processing'
  | 'visual_analysis'
  | 'chunking'
  | 'embedding'
  | 'indexing'
  | 'completed'
  | 'partially_completed'
  | 'failed';

export interface DocumentResponse {
  id: string;
  workspace_id: string;
  filename: string;
  file_type: string;
  file_size_bytes: number;
  status: IngestionStatus | string;
  created_at: string;
  updated_at: string;
}

export interface IngestionJobResponse {
  id: string;
  document_id: string;
  workspace_id: string;
  status: IngestionStatus | string;
  stage: string;
  error_message: string | null;
  retry_count: number;
  created_at: string;
  updated_at: string;
}

export interface DocumentUploadResponse {
  document: DocumentResponse;
  job: IngestionJobResponse;
}

export interface DocumentChunkResponse {
  id: string;
  document_id: string;
  workspace_id: string;
  chunk_index: number;
  content: string;
  page_number: number | null;
  section_heading: string | null;
  char_count: number;
  metadata_json: Record<string, unknown> | null;
  created_at: string;
}

export type CsvLogicalType =
  | 'numeric'
  | 'categorical'
  | 'datetime'
  | 'boolean'
  | 'text';

export interface CsvColumnSchema {
  name: string;
  dtype: string;
  logical_type: CsvLogicalType;
  null_count: number;
  distinct_count: number;
  sample_values: string[];
}

export interface CsvDatasetResponse {
  id: string;
  workspace_id: string;
  name: string;
  file_size_bytes: number;
  row_count: number;
  column_count: number;
  columns_schema: CsvColumnSchema[];
  created_at: string;
}
