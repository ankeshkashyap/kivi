"""Pydantic schemas for auth requests and responses."""

from datetime import datetime
from typing import Any, Literal, Optional
import uuid

from pydantic import BaseModel, EmailStr, Field, field_validator


class UserResponse(BaseModel):
    """Safe user representation — never includes the password hash."""

    id: uuid.UUID
    email: str
    is_active: bool

    model_config = {"from_attributes": True}


class UserCreate(BaseModel):
    """Registration request body."""

    email: EmailStr
    password: str = Field(min_length=8)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        """Lowercase and strip whitespace from the email."""
        return value.strip().lower()


class UserLogin(BaseModel):
    """Login request body."""

    email: EmailStr
    password: str

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        return value.strip().lower()


class TokenResponse(BaseModel):
    """Login response."""

    access_token: str
    token_type: str = "bearer"
    expires_in: int


class WorkspaceCreate(BaseModel):
    """Create-workspace request body."""

    name: str = Field(min_length=1, max_length=255)
    description: Optional[str] = None


class WorkspaceUpdate(BaseModel):
    """Update-workspace request body. All fields optional — only provided fields change."""

    name: Optional[str] = Field(default=None, min_length=1, max_length=255)
    description: Optional[str] = None


class WorkspaceResponse(BaseModel):
    """Workspace response. Owner is always the authenticated user."""

    id: uuid.UUID
    name: str
    description: Optional[str]
    owner_id: uuid.UUID
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


# ---------------------------------------------------------------------------
# Document / IngestionJob schemas (Day 3, Subgoal 3)
# ---------------------------------------------------------------------------


class DocumentResponse(BaseModel):
    """Public representation of an uploaded document."""

    id: uuid.UUID
    workspace_id: uuid.UUID
    filename: str
    file_type: str
    file_size_bytes: int
    status: str
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class IngestionJobResponse(BaseModel):
    """Public representation of an ingestion job."""

    id: uuid.UUID
    document_id: uuid.UUID
    workspace_id: uuid.UUID
    status: str
    stage: str
    error_message: Optional[str]
    retry_count: int
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class DocumentUploadResponse(BaseModel):
    """Response returned after a successful document upload."""

    document: DocumentResponse
    job: IngestionJobResponse


class DocumentChunkResponse(BaseModel):
    """Public representation of an extracted document chunk."""

    id: uuid.UUID
    document_id: uuid.UUID
    workspace_id: uuid.UUID
    chunk_index: int
    content: str
    page_number: Optional[int]
    section_heading: Optional[str]
    char_count: int
    metadata_json: Optional[dict[str, Any]]
    created_at: datetime

    model_config = {"from_attributes": True}


# ---------------------------------------------------------------------------
# CSV Dataset schemas (Day 11, Subgoal 1)
# ---------------------------------------------------------------------------


class CsvColumnSchema(BaseModel):
    """Inspected metadata for a single CSV column."""

    name: str
    dtype: str
    logical_type: Literal["numeric", "categorical", "datetime", "boolean", "text"]
    null_count: int
    distinct_count: int
    sample_values: list[str]


class CsvDatasetResponse(BaseModel):
    """Uploaded CSV dataset metadata and inspected column schema."""

    id: uuid.UUID
    workspace_id: uuid.UUID
    name: str
    file_size_bytes: int
    row_count: int
    column_count: int
    columns_schema: list[CsvColumnSchema]
    created_at: datetime

    model_config = {"from_attributes": True}


# ---------------------------------------------------------------------------
# Sandboxed Analytical Engine schemas (Day 11, Subgoal 2)
# ---------------------------------------------------------------------------


class AnalyticalFilter(BaseModel):
    """Schema-validated row filter predicate."""

    column: str = Field(min_length=1)
    operator: Literal["==", "!=", ">", ">=", "<", "<=", "in", "contains"]
    value: Any


class AnalyticalAggregation(BaseModel):
    """Schema-validated aggregation specification."""

    column: str = Field(min_length=1)
    function: Literal["sum", "mean", "min", "max", "count", "median"]
    alias: Optional[str] = None


class AnalyticalPlan(BaseModel):
    """Strict typed analytical execution plan (never raw SQL or Python)."""

    operation: Literal[
        "summary",
        "aggregate",
        "groupby_aggregate",
        "trend",
        "missing_values",
        "anomalies",
    ]
    target_column: Optional[str] = None
    group_by: list[str] = Field(default_factory=list)
    aggregations: list[AnalyticalAggregation] = Field(default_factory=list)
    filters: list[AnalyticalFilter] = Field(default_factory=list)
    sort_by: Optional[str] = None
    sort_order: Literal["asc", "desc"] = "desc"
    limit: int = Field(default=50, ge=1, le=200)
    chart_type: Optional[Literal["bar", "line", "pie", "table"]] = None

    @field_validator("group_by", mode="before")
    @classmethod
    def normalize_group_by(cls, value: object) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            cleaned = value.strip()
            return [cleaned] if cleaned else []
        if isinstance(value, list):
            return [str(v).strip() for v in value if str(v).strip()]
        raise ValueError("group_by must be a list of column names or a string")


class ChartSpec(BaseModel):
    """Frontend-ready chart specification derived from analytical output."""

    chart_type: Literal["bar", "line", "pie", "table"]
    title: str
    x_key: str
    y_keys: list[str]
    data: list[dict[str, Any]]


class AnalyticalResult(BaseModel):
    """Deterministic analytical computation output with optional chart spec."""

    operation: str
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    summary_metrics: dict[str, Any] = Field(default_factory=dict)
    chart: Optional[ChartSpec] = None


class CsvQueryRequest(BaseModel):
    """Natural-language analytical question over a CSV dataset."""

    question: str = Field(min_length=1, max_length=1000)
    conversation_id: Optional[uuid.UUID] = None

    @field_validator("question")
    @classmethod
    def reject_blank_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be blank.")
        return cleaned


class CsvQueryResponse(BaseModel):
    """Validated analytical plan, computed DuckDB results, chart, and explanation."""

    dataset_id: uuid.UUID
    question: str
    plan: AnalyticalPlan
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    summary_metrics: dict[str, Any]
    chart: Optional[ChartSpec] = None
    explanation: str
    explanation_degraded: bool


# ---------------------------------------------------------------------------
# Search schemas (Day 5, Subgoal 3 & Day 6, Subgoal 2)
# ---------------------------------------------------------------------------


class SearchRequest(BaseModel):
    """Workspace-scoped search request (vector or lexical)."""

    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    document_id: Optional[uuid.UUID] = None

    @field_validator("query")
    @classmethod
    def reject_blank_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Search query must not be blank.")
        return cleaned


class SearchResult(BaseModel):
    """Single matched chunk with provenance and relevance score."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    chunk_index: int
    page_number: Optional[int]
    section_heading: Optional[str]
    content: str
    score: float


class SearchResponse(BaseModel):
    """Workspace-scoped search response."""

    query: str
    results: list[SearchResult]


VectorSearchRequest = SearchRequest
VectorSearchResult = SearchResult
VectorSearchResponse = SearchResponse
LexicalSearchRequest = SearchRequest
LexicalSearchResult = SearchResult
LexicalSearchResponse = SearchResponse
HybridSearchRequest = SearchRequest


class HybridSearchResult(BaseModel):
    """Single fused chunk with RRF score and per-source rank provenance."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    chunk_index: int
    page_number: Optional[int]
    section_heading: Optional[str]
    content: str
    score: float
    vector_rank: Optional[int] = None
    lexical_rank: Optional[int] = None
    vector_score: Optional[float] = None
    lexical_score: Optional[float] = None
    sources: list[str]


class HybridSearchResponse(BaseModel):
    """Workspace-scoped hybrid RRF search response."""

    query: str
    results: list[HybridSearchResult]


class AdvancedSearchRequest(SearchRequest):
    """Advanced retrieval request with optional query expansion and reranking."""

    use_reranker: bool = True
    use_query_expansion: bool = False


class AdvancedSearchResult(HybridSearchResult):
    """Single result with both RRF and optional cross-encoder rerank provenance."""

    rrf_score: float
    rerank_score: Optional[float] = None


class AdvancedSearchResponse(BaseModel):
    """Advanced search response with per-stage execution metadata."""

    query: str
    queries_used: list[str]
    expanded: bool
    reranked: bool
    results: list[AdvancedSearchResult]


# ---------------------------------------------------------------------------
# Conversation & Message schemas (Day 8, Subgoal 1)
# ---------------------------------------------------------------------------


class ConversationCreate(BaseModel):
    """Request to create a workspace-scoped conversation."""

    title: str = Field(default="New Conversation", max_length=255)

    @field_validator("title", mode="before")
    @classmethod
    def normalize_title(cls, value: object) -> str:
        if value is None:
            return "New Conversation"
        if isinstance(value, str):
            cleaned = value.strip()
            return cleaned if cleaned else "New Conversation"
        raise ValueError("title must be a string")


class ConversationResponse(BaseModel):
    """Conversation metadata response."""

    id: uuid.UUID
    workspace_id: uuid.UUID
    user_id: uuid.UUID
    title: str
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class CitationResponse(BaseModel):
    """Verified source citation attached to an assistant message."""

    id: uuid.UUID
    message_id: uuid.UUID
    document_id: uuid.UUID
    chunk_id: Optional[uuid.UUID] = None
    evidence_index: int
    document_title: str
    page_number: Optional[int] = None
    quote: str
    created_at: datetime

    model_config = {"from_attributes": True}


# ---------------------------------------------------------------------------
# CSV Dataset schemas (Day 11, Subgoal 1)
# ---------------------------------------------------------------------------


class CsvColumnSchema(BaseModel):
    """Inspected metadata for a single CSV column."""

    name: str
    dtype: str
    logical_type: Literal["numeric", "categorical", "datetime", "boolean", "text"]
    null_count: int
    distinct_count: int
    sample_values: list[str]


class CsvDatasetResponse(BaseModel):
    """Uploaded CSV dataset metadata and inspected column schema."""

    id: uuid.UUID
    workspace_id: uuid.UUID
    name: str
    file_size_bytes: int
    row_count: int
    column_count: int
    columns_schema: list[CsvColumnSchema]
    created_at: datetime

    model_config = {"from_attributes": True}


# ---------------------------------------------------------------------------
# Sandboxed Analytical Engine schemas (Day 11, Subgoal 2)
# ---------------------------------------------------------------------------


class AnalyticalFilter(BaseModel):
    """Schema-validated row filter predicate."""

    column: str = Field(min_length=1)
    operator: Literal["==", "!=", ">", ">=", "<", "<=", "in", "contains"]
    value: Any


class AnalyticalAggregation(BaseModel):
    """Schema-validated aggregation specification."""

    column: str = Field(min_length=1)
    function: Literal["sum", "mean", "min", "max", "count", "median"]
    alias: Optional[str] = None


class AnalyticalPlan(BaseModel):
    """Strict typed analytical execution plan (never raw SQL or Python)."""

    operation: Literal[
        "summary",
        "aggregate",
        "groupby_aggregate",
        "trend",
        "missing_values",
        "anomalies",
    ]
    target_column: Optional[str] = None
    group_by: list[str] = Field(default_factory=list)
    aggregations: list[AnalyticalAggregation] = Field(default_factory=list)
    filters: list[AnalyticalFilter] = Field(default_factory=list)
    sort_by: Optional[str] = None
    sort_order: Literal["asc", "desc"] = "desc"
    limit: int = Field(default=50, ge=1, le=200)
    chart_type: Optional[Literal["bar", "line", "pie", "table"]] = None

    @field_validator("group_by", mode="before")
    @classmethod
    def normalize_group_by(cls, value: object) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            cleaned = value.strip()
            return [cleaned] if cleaned else []
        if isinstance(value, list):
            return [str(v).strip() for v in value if str(v).strip()]
        raise ValueError("group_by must be a list of column names or a string")


class ChartSpec(BaseModel):
    """Frontend-ready chart specification derived from analytical output."""

    chart_type: Literal["bar", "line", "pie", "table"]
    title: str
    x_key: str
    y_keys: list[str]
    data: list[dict[str, Any]]


class AnalyticalResult(BaseModel):
    """Deterministic analytical computation output with optional chart spec."""

    operation: str
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    summary_metrics: dict[str, Any] = Field(default_factory=dict)
    chart: Optional[ChartSpec] = None


class CsvQueryRequest(BaseModel):
    """Natural-language analytical question over a CSV dataset."""

    question: str = Field(min_length=1, max_length=1000)
    conversation_id: Optional[uuid.UUID] = None

    @field_validator("question")
    @classmethod
    def reject_blank_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be blank.")
        return cleaned


class CsvQueryResponse(BaseModel):
    """Validated analytical plan, computed DuckDB results, chart, and explanation."""

    dataset_id: uuid.UUID
    question: str
    plan: AnalyticalPlan
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    summary_metrics: dict[str, Any]
    chart: Optional[ChartSpec] = None
    explanation: str
    explanation_degraded: bool


class MessageResponse(BaseModel):
    """Single message turn within a conversation."""

    id: uuid.UUID
    conversation_id: uuid.UUID
    role: str
    content: str
    standalone_query: Optional[str] = None
    analytics_payload: Optional[dict[str, Any]] = None
    created_at: datetime
    citations: list[CitationResponse] = Field(default_factory=list)

    model_config = {"from_attributes": True}


class ConversationDetailResponse(ConversationResponse):
    """Conversation metadata paired with ordered messages."""

    messages: list[MessageResponse]


# ---------------------------------------------------------------------------
# Grounded Chat schemas (Day 8, Subgoal 3)
# ---------------------------------------------------------------------------


class ChatRequest(BaseModel):
    """Request to run a grounded RAG turn inside a conversation."""

    question: str = Field(min_length=1)
    top_k: Optional[int] = Field(default=None, ge=1, le=50)
    document_id: Optional[uuid.UUID] = None
    use_reranker: bool = True
    use_query_expansion: bool = False

    @field_validator("question")
    @classmethod
    def reject_blank_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be blank.")
        return cleaned


class EvidenceChunk(BaseModel):
    """Retrieved workspace chunk returned alongside a grounded chat reply."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_title: str
    chunk_index: int
    page_number: Optional[int] = None
    section_heading: Optional[str] = None
    content: str
    score: float
    sources: list[str]


class ChatResponse(BaseModel):
    """Grounded chat turn response with persisted messages and evidence."""

    conversation_id: uuid.UUID
    user_message: MessageResponse
    assistant_message: MessageResponse
    standalone_query: str
    query_rewritten: bool
    insufficient_evidence: bool
    evidence: list[EvidenceChunk]
    citations: list[CitationResponse] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Visual Asset schemas (Day 10, Subgoal 1)
# ---------------------------------------------------------------------------


class DocumentVisualResponse(BaseModel):
    """Persisted visual element or OCR scan metadata."""

    id: uuid.UUID
    workspace_id: uuid.UUID
    document_id: uuid.UUID
    page_number: Optional[int] = None
    element_type: str
    content_hash: str
    extracted_text: Optional[str] = None
    description: Optional[str] = None
    model_name: Optional[str] = None
    created_at: datetime

    model_config = {"from_attributes": True}


# ---------------------------------------------------------------------------
# CSV Dataset schemas (Day 11, Subgoal 1)
# ---------------------------------------------------------------------------


class CsvColumnSchema(BaseModel):
    """Inspected metadata for a single CSV column."""

    name: str
    dtype: str
    logical_type: Literal["numeric", "categorical", "datetime", "boolean", "text"]
    null_count: int
    distinct_count: int
    sample_values: list[str]


class CsvDatasetResponse(BaseModel):
    """Uploaded CSV dataset metadata and inspected column schema."""

    id: uuid.UUID
    workspace_id: uuid.UUID
    name: str
    file_size_bytes: int
    row_count: int
    column_count: int
    columns_schema: list[CsvColumnSchema]
    created_at: datetime

    model_config = {"from_attributes": True}


# ---------------------------------------------------------------------------
# Sandboxed Analytical Engine schemas (Day 11, Subgoal 2)
# ---------------------------------------------------------------------------


class AnalyticalFilter(BaseModel):
    """Schema-validated row filter predicate."""

    column: str = Field(min_length=1)
    operator: Literal["==", "!=", ">", ">=", "<", "<=", "in", "contains"]
    value: Any


class AnalyticalAggregation(BaseModel):
    """Schema-validated aggregation specification."""

    column: str = Field(min_length=1)
    function: Literal["sum", "mean", "min", "max", "count", "median"]
    alias: Optional[str] = None


class AnalyticalPlan(BaseModel):
    """Strict typed analytical execution plan (never raw SQL or Python)."""

    operation: Literal[
        "summary",
        "aggregate",
        "groupby_aggregate",
        "trend",
        "missing_values",
        "anomalies",
    ]
    target_column: Optional[str] = None
    group_by: list[str] = Field(default_factory=list)
    aggregations: list[AnalyticalAggregation] = Field(default_factory=list)
    filters: list[AnalyticalFilter] = Field(default_factory=list)
    sort_by: Optional[str] = None
    sort_order: Literal["asc", "desc"] = "desc"
    limit: int = Field(default=50, ge=1, le=200)
    chart_type: Optional[Literal["bar", "line", "pie", "table"]] = None

    @field_validator("group_by", mode="before")
    @classmethod
    def normalize_group_by(cls, value: object) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            cleaned = value.strip()
            return [cleaned] if cleaned else []
        if isinstance(value, list):
            return [str(v).strip() for v in value if str(v).strip()]
        raise ValueError("group_by must be a list of column names or a string")


class ChartSpec(BaseModel):
    """Frontend-ready chart specification derived from analytical output."""

    chart_type: Literal["bar", "line", "pie", "table"]
    title: str
    x_key: str
    y_keys: list[str]
    data: list[dict[str, Any]]


class AnalyticalResult(BaseModel):
    """Deterministic analytical computation output with optional chart spec."""

    operation: str
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    summary_metrics: dict[str, Any] = Field(default_factory=dict)
    chart: Optional[ChartSpec] = None


class CsvQueryRequest(BaseModel):
    """Natural-language analytical question over a CSV dataset."""

    question: str = Field(min_length=1, max_length=1000)
    conversation_id: Optional[uuid.UUID] = None

    @field_validator("question")
    @classmethod
    def reject_blank_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be blank.")
        return cleaned


class CsvQueryResponse(BaseModel):
    """Validated analytical plan, computed DuckDB results, chart, and explanation."""

    dataset_id: uuid.UUID
    question: str
    plan: AnalyticalPlan
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    summary_metrics: dict[str, Any]
    chart: Optional[ChartSpec] = None
    explanation: str
    explanation_degraded: bool
