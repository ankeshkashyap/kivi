import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
} from 'react';
import {
  AlertCircle,
  ArrowUp,
  Check,
  ChevronDown,
  Database,
  FileText,
  Loader2,
  MessageSquare,
  Plus,
  Sparkles,
  Trash2,
  X,
} from 'lucide-react';
import { useWorkspace } from '../hooks/useWorkspace';
import { api, ApiError } from '../lib/api';
import type {
  ConversationResponse,
  CsvDatasetResponse,
  CsvQueryResponse,
  MessageResponse,
} from '../types/api';
import { CsvChartCard } from './CsvChartCard';
import { MarkdownMessage } from './MarkdownMessage';

type QueryMode = 'rag' | 'csv';

type FeedItem =
  | { kind: 'rag'; id: string; message: MessageResponse }
  | {
      kind: 'csv';
      id: string;
      question: string;
      datasetName: string;
      result: CsvQueryResponse;
    };

const RAG_STARTER_PROMPTS = [
  'Summarize the key findings across uploaded documents with citations.',
  'Compare methods, assumptions, and limitations across sources.',
  'Extract all quantitative metrics and figures grounded in evidence.',
];

const CSV_STARTER_PROMPTS = [
  'Summarize column statistics, distributions, and missing values.',
  'Compare totals across the main categorical breakdown as a chart.',
  'Show the top 10 rows sorted by the primary numeric metric.',
];

function isAbortError(err: unknown): boolean {
  return err instanceof DOMException && err.name === 'AbortError';
}

function sortConversationsRecentFirst(
  list: ConversationResponse[],
): ConversationResponse[] {
  return [...list].sort((a, b) => {
    const ta = Date.parse(a.updated_at ?? a.created_at) || 0;
    const tb = Date.parse(b.updated_at ?? b.created_at) || 0;
    return tb - ta;
  });
}

export function ChatPanel() {
  const {
    activeWorkspaceId,
    activeWorkspace,
    selectedSource,
    selectCitation,
  } = useWorkspace();

  const [conversations, setConversations] = useState<ConversationResponse[]>(
    [],
  );
  const [activeConversationId, setActiveConversationId] = useState<
    string | null
  >(null);
  const [feedItems, setFeedItems] = useState<FeedItem[]>([]);
  const [docCount, setDocCount] = useState<number | null>(null);
  const [datasets, setDatasets] = useState<CsvDatasetResponse[]>([]);

  const [queryMode, setQueryMode] = useState<QueryMode>(() =>
    selectedSource?.kind === 'dataset' ? 'csv' : 'rag',
  );
  const [selectedDatasetId, setSelectedDatasetId] = useState<string | null>(
    () => (selectedSource?.kind === 'dataset' ? selectedSource.id : null),
  );

  const [loadingList, setLoadingList] = useState<boolean>(() =>
    Boolean(activeWorkspaceId),
  );
  const [loadingMessages, setLoadingMessages] = useState<boolean>(false);
  const [sending, setSending] = useState<boolean>(false);
  const [draft, setDraft] = useState<string>('');
  const [pendingQuestion, setPendingQuestion] = useState<string | null>(null);
  const [pendingMode, setPendingMode] = useState<QueryMode>('rag');
  const [error, setError] = useState<string | null>(null);

  const [menuOpen, setMenuOpen] = useState<boolean>(false);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const menuRef = useRef<HTMLDivElement | null>(null);
  const feedContainerRef = useRef<HTMLDivElement | null>(null);
  const feedEndRef = useRef<HTMLDivElement | null>(null);
  const sendAbortRef = useRef<AbortController | null>(null);
  const csvTurnCounterRef = useRef<number>(0);

  const activeConversation = useMemo(
    () => conversations.find((c) => c.id === activeConversationId) ?? null,
    [conversations, activeConversationId],
  );

  const activeDataset = useMemo(
    () =>
      datasets.find((d) => d.id === selectedDatasetId) ?? datasets[0] ?? null,
    [datasets, selectedDatasetId],
  );

  // Load workspace conversations, document count, and CSV datasets on mount
  useEffect(() => {
    if (!activeWorkspaceId) return;

    const controller = new AbortController();
    Promise.all([
      api.conversations.list(activeWorkspaceId, controller.signal),
      api.documents
        .list(activeWorkspaceId, controller.signal)
        .catch(() => null),
      api.datasets
        .list(activeWorkspaceId, controller.signal)
        .catch(() => null),
    ])
      .then(([convs, docs, csvs]) => {
        if (controller.signal.aborted) return;
        const sorted = sortConversationsRecentFirst(convs);
        setConversations(sorted);
        const firstId = sorted[0]?.id ?? null;
        if (firstId) {
          setLoadingMessages(true);
        }
        setActiveConversationId((prev) =>
          prev && sorted.some((c) => c.id === prev) ? prev : firstId,
        );
        if (docs !== null) {
          setDocCount(docs.length);
        }
        if (csvs !== null) {
          setDatasets(csvs);
          setSelectedDatasetId((prev) =>
            prev && csvs.some((d) => d.id === prev)
              ? prev
              : (csvs[0]?.id ?? null),
          );
        }
        setError(null);
      })
      .catch((err: unknown) => {
        if (isAbortError(err) || controller.signal.aborted) return;
        setError(
          err instanceof ApiError
            ? err.message
            : 'Unable to load workspace conversations.',
        );
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setLoadingList(false);
        }
      });

    return () => {
      controller.abort();
    };
  }, [activeWorkspaceId]);

  // Sync CSV dataset list and mode when user selects a CSV dataset in DocumentExplorer
  useEffect(() => {
    if (!activeWorkspaceId || selectedSource?.kind !== 'dataset') {
      return;
    }

    const controller = new AbortController();
    api.datasets
      .list(activeWorkspaceId, controller.signal)
      .then((csvs) => {
        if (controller.signal.aborted) return;
        setDatasets(csvs);
        setSelectedDatasetId(selectedSource.id);
        setQueryMode('csv');
      })
      .catch(() => {
        // Ignore transient sync failures; user can still refresh or switch manually
      });

    return () => {
      controller.abort();
    };
  }, [activeWorkspaceId, selectedSource]);

  // Load messages when activeConversationId changes
  useEffect(() => {
    if (!activeWorkspaceId || !activeConversationId) {
      return;
    }

    const controller = new AbortController();
    api.conversations
      .get(activeWorkspaceId, activeConversationId, controller.signal)
      .then((detail) => {
        if (controller.signal.aborted) return;
        setFeedItems(
          detail.messages.map((message) => ({
            kind: 'rag',
            id: message.id,
            message,
          })),
        );
      })
      .catch((err: unknown) => {
        if (isAbortError(err) || controller.signal.aborted) return;
        setError(
          err instanceof ApiError
            ? err.message
            : 'Unable to load conversation messages.',
        );
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setLoadingMessages(false);
        }
      });

    return () => {
      controller.abort();
    };
  }, [activeWorkspaceId, activeConversationId]);

  // Abort any in-flight send request on unmount / workspace change
  useEffect(() => {
    return () => {
      sendAbortRef.current?.abort();
    };
  }, []);

  // Scroll to bottom when opening/switching threads or when feed/pending updates
  useEffect(() => {
    if (loadingMessages) return;
    const raf = requestAnimationFrame(() => {
      const container = feedContainerRef.current;
      if (container) {
        container.scrollTop = container.scrollHeight;
      } else {
        feedEndRef.current?.scrollIntoView({ block: 'end' });
      }
    });
    return () => cancelAnimationFrame(raf);
  }, [
    activeConversationId,
    loadingMessages,
    feedItems.length,
    pendingQuestion,
    sending,
  ]);

  // Close conversation dropdown on outside click or Escape
  useEffect(() => {
    if (!menuOpen) return;
    const onMouseDown = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
        setConfirmDeleteId(null);
      }
    };
    const onKeyDown = (e: globalThis.KeyboardEvent) => {
      if (e.key === 'Escape') {
        setMenuOpen(false);
        setConfirmDeleteId(null);
      }
    };
    window.addEventListener('mousedown', onMouseDown);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('mousedown', onMouseDown);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [menuOpen]);

  const handleModeChange = (nextMode: QueryMode) => {
    setQueryMode(nextMode);
    setError(null);
    if (nextMode === 'csv' && activeWorkspaceId) {
      api.datasets
        .list(activeWorkspaceId)
        .then((csvs) => {
          setDatasets(csvs);
          setSelectedDatasetId((prev) =>
            prev && csvs.some((d) => d.id === prev)
              ? prev
              : (csvs[0]?.id ?? null),
          );
        })
        .catch(() => {
          // Non-fatal background refresh
        });
    }
  };

  const selectConversation = (conversationId: string) => {
    setMenuOpen(false);
    setConfirmDeleteId(null);
    if (conversationId === activeConversationId) return;
    setError(null);
    setLoadingMessages(true);
    setFeedItems([]);
    selectCitation(null);
    setActiveConversationId(conversationId);
  };

  const handleNewChat = async () => {
    if (!activeWorkspaceId || sending) return;
    setMenuOpen(false);
    setConfirmDeleteId(null);
    setError(null);

    try {
      const created = await api.conversations.create(activeWorkspaceId);
      setConversations((prev) => [created, ...prev]);
      setActiveConversationId(created.id);
      setFeedItems([]);
      setLoadingMessages(false);
      selectCitation(null);
    } catch (err: unknown) {
      setError(
        err instanceof ApiError
          ? err.message
          : 'Failed to create conversation.',
      );
    }
  };

  const handleDeleteConversation = async (conversationId: string) => {
    if (!activeWorkspaceId) return;
    setDeletingId(conversationId);
    setError(null);

    try {
      await api.conversations.delete(activeWorkspaceId, conversationId);
      const remaining = conversations.filter((c) => c.id !== conversationId);
      setConversations(remaining);
      setConfirmDeleteId(null);

      if (activeConversationId === conversationId) {
        const nextId = remaining[0]?.id ?? null;
        setActiveConversationId(nextId);
        setFeedItems([]);
        setLoadingMessages(Boolean(nextId));
        selectCitation(null);
      }
    } catch (err: unknown) {
      setError(
        err instanceof ApiError
          ? err.message
          : 'Failed to delete conversation.',
      );
    } finally {
      setDeletingId(null);
    }
  };

  const submitQuestion = async (rawQuestion?: string) => {
    if (!activeWorkspaceId || sending) return;

    const question = (rawQuestion ?? draft).trim();
    if (!question) return;

    if (queryMode === 'csv' && !activeDataset) {
      setError(
        'No CSV dataset is available in this workspace. Upload a .csv file in Sources first.',
      );
      return;
    }

    setError(null);
    setSending(true);
    setPendingMode(queryMode);
    setPendingQuestion(question);

    const controller = new AbortController();
    sendAbortRef.current?.abort();
    sendAbortRef.current = controller;

    try {
      if (queryMode === 'csv' && activeDataset) {
        const result = await api.datasets.query(
          activeWorkspaceId,
          activeDataset.id,
          { question },
          controller.signal,
        );
        if (controller.signal.aborted) return;

        csvTurnCounterRef.current += 1;
        const turnId = `csv-${csvTurnCounterRef.current}`;
        setFeedItems((prev) => [
          ...prev,
          {
            kind: 'csv',
            id: turnId,
            question,
            datasetName: activeDataset.name,
            result,
          },
        ]);
        setDraft('');
        return;
      }

      let targetConversationId = activeConversationId;
      let createdConv: ConversationResponse | null = null;

      if (!targetConversationId) {
        createdConv = await api.conversations.create(activeWorkspaceId, {
          title: question.slice(0, 80),
        });
        if (controller.signal.aborted) return;
        targetConversationId = createdConv.id;
        setConversations((prev) => [createdConv!, ...prev]);
        setActiveConversationId(createdConv.id);
      }

      const res = await api.conversations.sendMessage(
        activeWorkspaceId,
        targetConversationId,
        { question },
        controller.signal,
      );
      if (controller.signal.aborted) return;

      const hydratedAssistant: MessageResponse = {
        ...res.assistant_message,
        citations:
          res.assistant_message.citations.length > 0
            ? res.assistant_message.citations
            : res.citations,
      };

      setFeedItems((prev) => [
        ...prev,
        { kind: 'rag', id: res.user_message.id, message: res.user_message },
        {
          kind: 'rag',
          id: hydratedAssistant.id,
          message: hydratedAssistant,
        },
      ]);
      setDraft('');

      setConversations((prev) =>
        sortConversationsRecentFirst(
          prev.map((c) =>
            c.id === targetConversationId
              ? {
                  ...c,
                  title:
                    c.title === 'New Conversation'
                      ? question.length <= 80
                        ? question
                        : `${question.slice(0, 77).trimEnd()}...`
                      : c.title,
                  updated_at: hydratedAssistant.created_at,
                }
              : c,
          ),
        ),
      );
    } catch (err: unknown) {
      if (isAbortError(err) || controller.signal.aborted) return;
      setError(
        err instanceof ApiError
          ? err.message
          : 'Failed to generate response. Your prompt was preserved.',
      );
    } finally {
      if (!controller.signal.aborted) {
        setPendingQuestion(null);
        setSending(false);
      }
    }
  };

  const handleFormSubmit = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    void submitQuestion();
  };

  const handleTextareaKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      void submitQuestion();
    }
  };

  const starterPrompts =
    queryMode === 'csv' ? CSV_STARTER_PROMPTS : RAG_STARTER_PROMPTS;
  const csvBlocked = queryMode === 'csv' && !activeDataset;

  return (
    <div className="flex flex-1 flex-col h-full min-h-0 overflow-hidden">
      {/* Compact Top Conversation Bar */}
      <div className="h-11 px-4 border-b border-[var(--color-border)] surface-paper flex items-center justify-between gap-3 shrink-0">
        <div className="flex items-center gap-2.5 min-w-0">
          <MessageSquare
            className="h-3.5 w-3.5 text-[var(--color-cyan)] shrink-0"
            strokeWidth={1.5}
          />

          {/* Conversation Selector Dropdown */}
          <div ref={menuRef} className="relative min-w-0">
            <button
              type="button"
              onClick={() => setMenuOpen((prev) => !prev)}
              aria-expanded={menuOpen}
              aria-haspopup="listbox"
              disabled={loadingList}
              className="inline-flex items-center gap-2 max-w-[220px] sm:max-w-[320px] rounded-[var(--control-radius)] border border-[var(--color-border)] bg-[var(--color-bg-canvas)]/85 hover:border-[var(--color-border-strong)] px-2.5 py-1 text-xs font-medium text-[var(--color-ink-display)] transition-colors duration-150"
            >
              <span className="truncate">
                {loadingList
                  ? 'Loading chats...'
                  : activeConversation
                    ? activeConversation.title
                    : 'New research thread'}
              </span>
              <ChevronDown
                className="h-3.5 w-3.5 shrink-0 text-[var(--color-ink-secondary)]"
                strokeWidth={1.5}
              />
            </button>

            {menuOpen && (
              <div
                role="listbox"
                aria-label="Conversations"
                className="absolute left-0 mt-1.5 w-76 rounded-[var(--panel-radius)] border surface-smoked-glass py-1.5 z-30"
              >
                <div className="px-3 py-1 flex items-center justify-between border-b border-[var(--color-border)]">
                  <span className="font-mono text-[11px] text-[var(--color-ink-secondary)]">
                    Threads ({conversations.length})
                  </span>
                  <button
                    type="button"
                    onClick={() => void handleNewChat()}
                    className="inline-flex items-center gap-1 font-mono text-[11px] font-medium text-[var(--color-accent)] hover:text-[var(--color-accent-hover)]"
                  >
                    <Plus className="h-3 w-3" strokeWidth={1.75} />
                    <span>New Chat</span>
                  </button>
                </div>

                {conversations.length === 0 ? (
                  <p className="px-3 py-2.5 text-xs text-[var(--color-ink-secondary)]">
                    No conversations yet. Ask a question below to start.
                  </p>
                ) : (
                  <div className="max-h-64 overflow-y-auto py-1">
                    {conversations.map((conv) => {
                      const isActive = conv.id === activeConversationId;
                      const isConfirming = confirmDeleteId === conv.id;
                      return (
                        <div
                          key={conv.id}
                          className={`px-3 py-1.5 transition-colors duration-150 ${
                            isActive
                              ? 'bg-[var(--color-bg-subtle)] text-[var(--color-ink-display)]'
                              : 'text-[var(--color-ink-primary)] hover:bg-[var(--color-bg-elevated)]'
                          }`}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <button
                              type="button"
                              role="option"
                              aria-selected={isActive}
                              onClick={() => selectConversation(conv.id)}
                              className="flex-1 min-w-0 flex items-center gap-2 text-left text-xs"
                            >
                              <span className="w-3.5 shrink-0 flex items-center justify-center">
                                {isActive && (
                                  <Check
                                    className="h-3.5 w-3.5 text-[var(--color-accent)]"
                                    strokeWidth={2}
                                  />
                                )}
                              </span>
                              <span className="truncate font-medium">
                                {conv.title}
                              </span>
                            </button>

                            {!isConfirming && (
                              <button
                                type="button"
                                aria-label={`Delete conversation ${conv.title}`}
                                onClick={(e) => {
                                  e.stopPropagation();
                                  setConfirmDeleteId(conv.id);
                                }}
                                className="p-1 rounded-[2px] text-[var(--color-ink-secondary)] hover:text-[var(--color-accent)] shrink-0"
                              >
                                <Trash2 className="h-3.5 w-3.5" strokeWidth={1.5} />
                              </button>
                            )}
                          </div>

                          {isConfirming && (
                            <div className="mt-1.5 flex items-center justify-between gap-2 border-t border-[var(--color-border)] pt-1.5">
                              <span className="font-mono text-[10px] text-[var(--color-ink-primary)]">
                                Delete thread?
                              </span>
                              <div className="flex items-center gap-1.5">
                                <button
                                  type="button"
                                  disabled={deletingId === conv.id}
                                  onClick={() => setConfirmDeleteId(null)}
                                  className="px-2 py-0.5 rounded-[2px] border border-[var(--color-border)] font-mono text-[10px] text-[var(--color-ink-secondary)] hover:text-[var(--color-ink-display)]"
                                >
                                  Cancel
                                </button>
                                <button
                                  type="button"
                                  disabled={deletingId === conv.id}
                                  onClick={() =>
                                    void handleDeleteConversation(conv.id)
                                  }
                                  className="px-2 py-0.5 rounded-[2px] bg-[var(--color-accent)] hover:bg-[var(--color-accent-hover)] font-mono text-[10px] font-medium text-[var(--color-accent-ink)] disabled:opacity-60"
                                >
                                  {deletingId === conv.id ? 'Deleting' : 'Delete'}
                                </button>
                              </div>
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => void handleNewChat()}
            disabled={!activeWorkspaceId || sending}
            className="inline-flex items-center gap-1 rounded-[var(--control-radius)] border border-[var(--color-border-strong)] bg-[var(--color-bg-canvas)]/75 hover:border-[var(--color-cyan)] disabled:opacity-50 px-2.5 py-1 text-xs font-medium text-[var(--color-ink-display)] transition-colors duration-150"
          >
            <Plus className="h-3.5 w-3.5 text-[var(--color-cyan)]" strokeWidth={1.75} />
            <span>New Chat</span>
          </button>
        </div>
      </div>

      {/* Scrollable Message & Analytical Feed */}
      <div
        ref={feedContainerRef}
        className="flex-1 min-h-0 overflow-y-auto px-4 sm:px-6 py-5"
      >
        <div className="mx-auto max-w-3xl space-y-5">
          {loadingMessages ? (
            <div className="py-12 flex items-center justify-center gap-2 font-mono text-xs text-[var(--color-ink-secondary)]">
              <Loader2 className="h-3.5 w-3.5 animate-spin text-[var(--color-cyan)]" />
              <span>Loading conversation history...</span>
            </div>
          ) : feedItems.length === 0 && !pendingQuestion ? (
            <div className="py-8 space-y-6">
              <div className="rounded-[var(--panel-radius)] border border-[var(--color-border)] surface-paper p-5 space-y-2.5">
                <div className="flex items-center gap-2 font-mono text-xs text-[var(--color-cyan)]">
                  <Sparkles
                    className="h-3.5 w-3.5 text-[var(--color-accent)]"
                    strokeWidth={1.75}
                  />
                  <span>
                    {queryMode === 'csv'
                      ? 'Deterministic DuckDB CSV Analytics'
                      : 'Grounded Hybrid RAG'}
                  </span>
                </div>
                <h2 className="text-base font-medium text-[var(--color-ink-display)]">
                  {queryMode === 'csv'
                    ? `Analyze tabular data in ${activeWorkspace?.name ?? 'this workspace'}`
                    : `Query ${activeWorkspace?.name ?? 'this workspace'} with verified citations`}
                </h2>
                <p className="text-xs leading-relaxed text-[var(--color-ink-secondary)]">
                  {queryMode === 'csv'
                    ? 'Questions translate into schema-validated analytical plans compiled inside a 256 MB read-only DuckDB sandbox with interactive charts and auditable query plans.'
                    : 'Answers synthesize retrieved passages via pgvector + PostgreSQL full-text RRF and CPU cross-encoder reranking. Every inline [N] citation resolves directly to an indexed workspace chunk.'}
                </p>

                {queryMode === 'rag' && docCount === 0 && (
                  <p className="rounded-[var(--control-radius)] border border-[var(--color-accent-border)] bg-[var(--color-accent-soft)] px-3 py-2 text-xs text-[var(--color-accent)]">
                    No documents are uploaded in this workspace yet. Upload
                    PDF, DOCX, PPTX, TXT, or MD sources in the left Sources pane
                    to ground answers.
                  </p>
                )}

                {queryMode === 'csv' && datasets.length === 0 && (
                  <p className="rounded-[var(--control-radius)] border border-[var(--color-accent-border)] bg-[var(--color-accent-soft)] px-3 py-2 text-xs text-[var(--color-accent)]">
                    No CSV datasets are uploaded in this workspace yet. Upload
                    a <code className="font-mono">.csv</code> file in the left
                    Sources pane to run DuckDB analytics.
                  </p>
                )}
              </div>

              <div className="space-y-2">
                <p className="font-mono text-[11px] uppercase tracking-wider text-[var(--color-ink-secondary)]">
                  {queryMode === 'csv'
                    ? 'CSV Analytical Prompts'
                    : 'Starter Prompts'}
                </p>
                <div className="grid grid-cols-1 gap-2">
                  {starterPrompts.map((promptText) => (
                    <button
                      key={promptText}
                      type="button"
                      disabled={sending || csvBlocked}
                      onClick={() => void submitQuestion(promptText)}
                      className="rounded-[var(--panel-radius)] border border-[var(--color-border)] surface-paper hover:border-[var(--color-border-strong)] disabled:opacity-50 px-3.5 py-2.5 text-left text-xs text-[var(--color-ink-primary)] hover:text-[var(--color-ink-display)] transition-colors duration-150"
                    >
                      {promptText}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          ) : (
            <>
              {feedItems.map((item) => {
                if (item.kind === 'csv') {
                  return (
                    <div key={item.id} className="space-y-4">
                      <article className="flex justify-end">
                        <div className="max-w-[85%] space-y-1">
                          <div className="flex justify-end font-mono text-[10px] text-[var(--color-accent)]">
                            CSV Analytics · {item.datasetName}
                          </div>
                          <div className="rounded-[var(--panel-radius)] border border-[var(--color-accent-border)] bg-[var(--color-bg-subtle)] px-4 py-2.5 text-sm leading-relaxed text-[var(--color-ink-display)] whitespace-pre-wrap">
                            {item.question}
                          </div>
                        </div>
                      </article>

                      <article className="flex justify-start">
                        <div className="w-full rounded-[var(--panel-radius)] border border-[var(--color-border)] surface-paper p-4 sm:p-5 space-y-3.5">
                          <div className="flex items-center justify-between gap-2 border-b border-[var(--color-border)] pb-2">
                            <span className="inline-flex items-center gap-1.5 font-mono text-[11px] uppercase tracking-wider text-[var(--color-cyan)]">
                              <Database
                                className="h-3.5 w-3.5 text-[var(--color-accent)]"
                                strokeWidth={1.5}
                              />
                              <span>DuckDB Analytics</span>
                            </span>
                            {item.result.explanation_degraded && (
                              <span className="rounded-[2px] border border-[var(--color-accent-border)] bg-[var(--color-accent-soft)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--color-accent)]">
                                Deterministic summary
                              </span>
                            )}
                          </div>

                          <MarkdownMessage content={item.result.explanation} />

                          <CsvChartCard
                            result={item.result}
                            datasetName={item.datasetName}
                          />
                        </div>
                      </article>
                    </div>
                  );
                }

                const msg = item.message;
                const isUser = msg.role === 'user';
                return (
                  <article
                    key={item.id}
                    className={`flex ${isUser ? 'justify-end' : 'justify-start'}`}
                  >
                    {isUser ? (
                      <div className="max-w-[85%] rounded-[var(--panel-radius)] border border-[var(--color-border-strong)] bg-[var(--color-bg-subtle)] px-4 py-2.5 text-sm leading-relaxed text-[var(--color-ink-display)] whitespace-pre-wrap">
                        {msg.content}
                      </div>
                    ) : (
                      <div className="w-full rounded-[var(--panel-radius)] border border-[var(--color-border)] surface-paper p-4 sm:p-5 space-y-2">
                        <div className="flex items-center justify-between gap-2 border-b border-[var(--color-border)] pb-2">
                          <span className="font-mono text-[11px] uppercase tracking-wider text-[var(--color-cyan)]">
                            Kivi Research
                          </span>
                          {msg.standalone_query && (
                            <span
                              title={`Standalone retrieval query: ${msg.standalone_query}`}
                              className="truncate max-w-[260px] font-mono text-[10px] text-[var(--color-ink-secondary)]"
                            >
                              Query: {msg.standalone_query}
                            </span>
                          )}
                        </div>

                        <MarkdownMessage
                          content={msg.content}
                          citations={msg.citations}
                        />
                      </div>
                    )}
                  </article>
                );
              })}

              {pendingQuestion && (
                <>
                  <article className="flex justify-end">
                    <div className="max-w-[85%] rounded-[var(--panel-radius)] border border-[var(--color-border-strong)] bg-[var(--color-bg-subtle)] px-4 py-2.5 text-sm leading-relaxed text-[var(--color-ink-display)] whitespace-pre-wrap">
                      {pendingQuestion}
                    </div>
                  </article>
                  <article className="flex justify-start">
                    <div className="w-full rounded-[var(--panel-radius)] border border-[var(--color-border)] surface-paper p-4 flex items-center gap-2.5 font-mono text-xs text-[var(--color-cyan)]">
                      <Loader2
                        className="h-3.5 w-3.5 animate-spin text-[var(--color-accent)]"
                        strokeWidth={1.75}
                      />
                      <span>
                        {pendingMode === 'csv'
                          ? 'Planning & executing DuckDB analytical query...'
                          : 'Searching workspace evidence & verifying citations...'}
                      </span>
                    </div>
                  </article>
                </>
              )}
            </>
          )}
          <div ref={feedEndRef} />
        </div>
      </div>

      {/* Sticky Composer Footer with Mode Toggle */}
      <div className="border-t border-[var(--color-border)] surface-paper px-4 sm:px-6 py-3 shrink-0">
        <div className="mx-auto max-w-3xl space-y-2.5">
          {/* Mode Toggle & CSV Dataset Picker */}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div
              role="group"
              aria-label="Query mode"
              className="inline-flex rounded-[var(--control-radius)] border border-[var(--color-border)] bg-[var(--color-bg-canvas)] p-0.5"
            >
              <button
                type="button"
                aria-pressed={queryMode === 'rag'}
                onClick={() => handleModeChange('rag')}
                className={`inline-flex items-center gap-1.5 rounded-[2px] px-2.5 py-1 font-mono text-[11px] font-medium transition-colors duration-150 ${
                  queryMode === 'rag'
                    ? 'bg-[var(--color-bg-subtle)] text-[var(--color-cyan)] border border-[var(--color-border-strong)]'
                    : 'text-[var(--color-ink-secondary)] hover:text-[var(--color-ink-display)] border border-transparent'
                }`}
              >
                <FileText className="h-3 w-3" strokeWidth={1.5} />
                <span>Documents (RAG)</span>
              </button>
              <button
                type="button"
                aria-pressed={queryMode === 'csv'}
                onClick={() => handleModeChange('csv')}
                className={`inline-flex items-center gap-1.5 rounded-[2px] px-2.5 py-1 font-mono text-[11px] font-medium transition-colors duration-150 ${
                  queryMode === 'csv'
                    ? 'bg-[var(--color-accent-soft)] text-[var(--color-accent)] border border-[var(--color-accent-border)]'
                    : 'text-[var(--color-ink-secondary)] hover:text-[var(--color-ink-display)] border border-transparent'
                }`}
              >
                <Database className="h-3 w-3" strokeWidth={1.5} />
                <span>CSV Analytics</span>
              </button>
            </div>

            {queryMode === 'csv' &&
              (datasets.length > 0 && activeDataset ? (
                <div className="flex items-center gap-2 min-w-0">
                  <label
                    htmlFor="csv-dataset-select"
                    className="font-mono text-[10px] uppercase tracking-wider text-[var(--color-ink-secondary)]"
                  >
                    Dataset
                  </label>
                  <select
                    id="csv-dataset-select"
                    aria-label="Select CSV dataset"
                    value={activeDataset.id}
                    onChange={(e) => setSelectedDatasetId(e.target.value)}
                    className="max-w-[220px] rounded-[var(--control-radius)] border border-[var(--color-border-strong)] bg-[var(--color-bg-canvas)] px-2 py-1 font-mono text-[11px] text-[var(--color-ink-display)] focus:outline-none focus:border-[var(--color-accent)]"
                  >
                    {datasets.map((ds) => (
                      <option key={ds.id} value={ds.id}>
                        {ds.name} ({ds.row_count}×{ds.column_count})
                      </option>
                    ))}
                  </select>
                </div>
              ) : (
                <span className="font-mono text-[11px] text-[var(--color-accent)]">
                  Upload a .csv file in Sources to query
                </span>
              ))}
          </div>

          {error && (
            <div
              role="alert"
              className="flex items-start justify-between gap-2 rounded-[var(--control-radius)] border border-[var(--color-accent-border)] bg-[var(--color-accent-soft)] px-3 py-2 text-xs text-[var(--color-accent)]"
            >
              <span className="flex items-start gap-2 min-w-0">
                <AlertCircle
                  className="h-3.5 w-3.5 mt-0.5 shrink-0"
                  strokeWidth={1.75}
                />
                <span className="break-words">{error}</span>
              </span>
              <button
                type="button"
                onClick={() => setError(null)}
                aria-label="Dismiss chat error"
                className="p-0.5 shrink-0 hover:opacity-80"
              >
                <X className="h-3.5 w-3.5" strokeWidth={1.5} />
              </button>
            </div>
          )}

          <form onSubmit={handleFormSubmit} className="flex items-end gap-2">
            <textarea
              rows={2}
              value={draft}
              disabled={sending || !activeWorkspaceId || csvBlocked}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={handleTextareaKeyDown}
              placeholder={
                queryMode === 'csv'
                  ? activeDataset
                    ? `Ask DuckDB to analyze ${activeDataset.name}...`
                    : 'Upload a .csv dataset in the Sources panel first...'
                  : 'Ask a research question grounded in your workspace documents...'
              }
              aria-label="Research question"
              className="flex-1 rounded-[var(--control-radius)] border border-[var(--color-border)] bg-[var(--color-bg-canvas)] px-3 py-2 text-sm text-[var(--color-ink-display)] placeholder:text-[var(--color-ink-secondary)]/65 focus:outline-none focus:border-[var(--color-accent)] resize-none disabled:opacity-60"
            />
            <button
              type="submit"
              disabled={
                sending || !draft.trim() || !activeWorkspaceId || csvBlocked
              }
              aria-label="Send message"
              className="h-[42px] px-3.5 inline-flex items-center justify-center gap-1.5 rounded-[var(--control-radius)] bg-[var(--color-accent)] hover:bg-[var(--color-accent-hover)] disabled:opacity-50 text-xs font-medium text-[var(--color-accent-ink)] transition-colors duration-150 shrink-0"
            >
              {sending ? (
                <Loader2 className="h-4 w-4 animate-spin" strokeWidth={1.75} />
              ) : (
                <ArrowUp className="h-4 w-4" strokeWidth={2} />
              )}
              <span className="hidden sm:inline">
                {queryMode === 'csv' ? 'Analyze' : 'Send'}
              </span>
            </button>
          </form>

          <p className="font-mono text-[10px] text-[var(--color-ink-secondary)]">
            Enter to send · Shift+Enter for new line
          </p>
        </div>
      </div>
    </div>
  );
}
