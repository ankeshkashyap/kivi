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

export interface DocumentVisualResponse {
  id: string;
  workspace_id: string;
  document_id: string;
  page_number: number | null;
  element_type: 'image' | 'page_scan' | string;
  content_hash: string;
  extracted_text: string | null;
  description: string | null;
  model_name: string | null;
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

export interface ConversationCreate {
  title?: string | null;
}

export interface ConversationResponse {
  id: string;
  workspace_id: string;
  user_id: string;
  title: string;
  created_at: string;
  updated_at: string;
}

export interface CitationResponse {
  id: string;
  message_id: string;
  document_id: string;
  chunk_id: string | null;
  evidence_index: number;
  document_title: string;
  page_number: number | null;
  quote: string;
  created_at: string;
}

export interface MessageResponse {
  id: string;
  conversation_id: string;
  role: 'user' | 'assistant' | string;
  content: string;
  standalone_query: string | null;
  analytics_payload?: CsvAnalyticsPayload | null;
  created_at: string;
  citations: CitationResponse[];
}

export interface ConversationDetailResponse extends ConversationResponse {
  messages: MessageResponse[];
}

export interface ChatRequest {
  question: string;
  top_k?: number | null;
  document_id?: string | null;
  use_reranker?: boolean;
  use_query_expansion?: boolean;
}

export interface EvidenceChunk {
  chunk_id: string;
  document_id: string;
  document_title: string;
  chunk_index: number;
  page_number: number | null;
  section_heading: string | null;
  content: string;
  score: number;
  sources: string[];
}

export interface ChatResponse {
  conversation_id: string;
  user_message: MessageResponse;
  assistant_message: MessageResponse;
  standalone_query: string;
  query_rewritten: boolean;
  insufficient_evidence: boolean;
  evidence: EvidenceChunk[];
  citations: CitationResponse[];
}

export type AnalyticalFilterOperator =
  | '=='
  | '!='
  | '>'
  | '>='
  | '<'
  | '<='
  | 'in'
  | 'contains';

export type AnalyticalFilterValue =
  | string
  | number
  | boolean
  | null
  | Array<string | number | boolean>;

export interface AnalyticalFilter {
  column: string;
  operator: AnalyticalFilterOperator;
  value: AnalyticalFilterValue;
}

export type AnalyticalAggregationFunction =
  | 'sum'
  | 'mean'
  | 'min'
  | 'max'
  | 'count'
  | 'median';

export interface AnalyticalAggregation {
  column: string;
  function: AnalyticalAggregationFunction;
  alias?: string | null;
}

export type AnalyticalOperation =
  | 'summary'
  | 'aggregate'
  | 'groupby_aggregate'
  | 'trend'
  | 'missing_values'
  | 'anomalies';

export type ChartType = 'bar' | 'line' | 'pie' | 'table';

export interface AnalyticalPlan {
  operation: AnalyticalOperation;
  target_column: string | null;
  group_by: string[];
  aggregations: AnalyticalAggregation[];
  filters: AnalyticalFilter[];
  sort_by: string | null;
  sort_order: 'asc' | 'desc';
  limit: number;
  chart_type: ChartType | null;
}

export type AnalyticalRowValue =
  | string
  | number
  | boolean
  | null
  | Record<string, unknown>
  | Array<Record<string, unknown>>;
export type AnalyticalRow = Record<string, AnalyticalRowValue>;

export interface ChartSpec {
  chart_type: ChartType;
  title: string;
  x_key: string;
  y_keys: string[];
  data: AnalyticalRow[];
}

export interface CsvAnalyticsPayload {
  dataset_id: string;
  dataset_name: string;
  plan: AnalyticalPlan;
  columns: string[];
  rows: AnalyticalRow[];
  row_count: number;
  summary_metrics: Record<string, AnalyticalRowValue>;
  chart: ChartSpec | null;
  explanation_degraded: boolean;
}

export interface CsvQueryRequest {
  question: string;
  conversation_id?: string | null;
}

export interface CsvQueryResponse {
  dataset_id: string;
  question: string;
  plan: AnalyticalPlan;
  columns: string[];
  rows: AnalyticalRow[];
  row_count: number;
  summary_metrics: Record<string, AnalyticalRowValue>;
  chart: ChartSpec | null;
  explanation: string;
  explanation_degraded: boolean;
}
