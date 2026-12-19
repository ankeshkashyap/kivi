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
  'Summarize key findings with citations',
  'Compare methods and limitations',
  'Extract key metrics from sources',
];

const CSV_STARTER_PROMPTS = [
  'Summarize distributions and missing values',
  'Compare totals by main category',
  'Show top 10 rows by primary metric',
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

function hydrateMessagesToFeed(messages: MessageResponse[]): FeedItem[] {
  const items: FeedItem[] = [];
  for (let i = 0; i < messages.length; i += 1) {
    const msg = messages[i];
    const next = messages[i + 1];
    if (
      msg.role === 'user' &&
      next &&
      next.role === 'assistant' &&
      next.analytics_payload
    ) {
      const payload = next.analytics_payload;
      items.push({
        kind: 'csv',
        id: next.id,
        question: msg.content,
        datasetName: payload.dataset_name,
        result: {
          dataset_id: payload.dataset_id,
          question: msg.content,
          plan: payload.plan,
          columns: payload.columns,
          rows: payload.rows,
          row_count: payload.row_count,
          summary_metrics: payload.summary_metrics,
          chart: payload.chart,
          explanation: next.content,
          explanation_degraded: payload.explanation_degraded,
        },
      });
      i += 1;
      continue;
    }

    if (msg.role === 'assistant' && msg.analytics_payload) {
      const payload = msg.analytics_payload;
      items.push({
        kind: 'csv',
        id: msg.id,
        question: 'CSV Analytics Query',
        datasetName: payload.dataset_name,
        result: {
          dataset_id: payload.dataset_id,
          question: 'CSV Analytics Query',
          plan: payload.plan,
          columns: payload.columns,
          rows: payload.rows,
          row_count: payload.row_count,
          summary_metrics: payload.summary_metrics,
          chart: payload.chart,
          explanation: msg.content,
          explanation_degraded: payload.explanation_degraded,
        },
      });
      continue;
    }

    items.push({ kind: 'rag', id: msg.id, message: msg });
  }
  return items;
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
  const [showMarkersByMsgId, setShowMarkersByMsgId] = useState<
    Record<string, boolean>
  >({});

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
        setFeedItems(hydrateMessagesToFeed(detail.messages));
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
    setDraft('');

    const controller = new AbortController();
    sendAbortRef.current?.abort();
    sendAbortRef.current = controller;

    try {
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

      if (queryMode === 'csv' && activeDataset) {
        const result = await api.datasets.query(
          activeWorkspaceId,
          activeDataset.id,
          { question, conversation_id: targetConversationId },
          controller.signal,
        );
        if (controller.signal.aborted) return;

        csvTurnCounterRef.current += 1;
        const turnId = `csv-${csvTurnCounterRef.current}`;
        setPendingQuestion(null);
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

        const updatedAt = new Date().toISOString();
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
                    updated_at: updatedAt,
                  }
                : c,
            ),
          ),
        );
        return;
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

      setPendingQuestion(null);
      setFeedItems((prev) => [
        ...prev,
        { kind: 'rag', id: res.user_message.id, message: res.user_message },
        {
          kind: 'rag',
          id: hydratedAssistant.id,
          message: hydratedAssistant,
        },
      ]);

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
      setDraft(question);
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
      {/* Single Sleek 48px Workspace & Thread Header */}
      <div className="h-12 px-4 sm:px-5 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-sidebar)]/90 flex items-center justify-between gap-3 shrink-0">
        <div className="flex items-center gap-3 min-w-0">
          <h1 className="text-sm font-medium text-[var(--color-ink-display)] truncate">
            {activeWorkspace?.name ?? 'Research Workspace'}
          </h1>

          <span
            aria-hidden="true"
            className="h-3.5 w-px bg-[var(--color-border)] shrink-0"
          />

          {/* Compact Thread Switcher Pill */}
          <div ref={menuRef} className="relative min-w-0">
            <button
              type="button"
              onClick={() => setMenuOpen((prev) => !prev)}
              aria-expanded={menuOpen}
              aria-haspopup="listbox"
              disabled={loadingList}
              className="inline-flex items-center gap-1.5 max-w-[190px] sm:max-w-[260px] rounded-full border border-[var(--color-border)] bg-[var(--color-bg-canvas)]/70 hover:border-[var(--color-border-strong)] px-2.5 py-1 text-xs font-medium text-[var(--color-ink-primary)] hover:text-[var(--color-ink-display)] transition-colors duration-150"
            >
              <MessageSquare
                className="h-3 w-3 text-[var(--color-cyan)] shrink-0"
                strokeWidth={1.5}
              />
              <span className="truncate">
                {loadingList
                  ? 'Loading...'
                  : activeConversation
                    ? activeConversation.title
                    : 'New thread'}
              </span>
              <ChevronDown
                className="h-3 w-3 shrink-0 text-[var(--color-ink-secondary)]"
                strokeWidth={1.5}
              />
            </button>

            {menuOpen && (
              <div
                role="listbox"
                aria-label="Conversations"
                className="absolute left-0 mt-1.5 w-76 rounded-xl border border-[var(--color-border)] surface-smoked-glass py-1.5 z-30"
              >
                <div className="px-3 py-1 flex items-center justify-between border-b border-[var(--color-border-subtle)]">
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
                              : 'text-[var(--color-ink-primary)] hover:bg-[var(--color-bg-subtle)]/60'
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
                                className="p-1 rounded-lg text-[var(--color-ink-secondary)] hover:text-[var(--color-accent)] shrink-0"
                              >
                                <Trash2 className="h-3.5 w-3.5" strokeWidth={1.5} />
                              </button>
                            )}
                          </div>

                          {isConfirming && (
                            <div className="mt-1.5 flex items-center justify-between gap-2 border-t border-white/[0.06] pt-1.5">
                              <span className="font-mono text-[10px] text-[var(--color-ink-primary)]">
                                Delete thread?
                              </span>
                              <div className="flex items-center gap-1.5">
                                <button
                                  type="button"
                                  disabled={deletingId === conv.id}
                                  onClick={() => setConfirmDeleteId(null)}
                                  className="px-2 py-0.5 rounded-lg border border-white/10 font-mono text-[10px] text-[var(--color-ink-secondary)] hover:text-[var(--color-ink-display)]"
                                >
                                  Cancel
                                </button>
                                <button
                                  type="button"
                                  disabled={deletingId === conv.id}
                                  onClick={() =>
                                    void handleDeleteConversation(conv.id)
                                  }
                                  className="px-2 py-0.5 rounded-lg bg-[var(--color-accent)] hover:bg-[var(--color-accent-hover)] font-mono text-[10px] font-medium text-[var(--color-accent-ink)] disabled:opacity-60"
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
            className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--color-border)] bg-transparent hover:border-[var(--color-border-strong)] disabled:opacity-50 px-2.5 py-1 text-xs font-medium text-[var(--color-ink-display)] transition-colors duration-150"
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
            <div className="mx-auto max-w-2xl pt-12 pb-6 text-center space-y-7">
              <div className="space-y-2.5">
                <div className="inline-flex items-center gap-1.5 rounded-full border border-[var(--color-border)] bg-[var(--color-bg-card)] px-3 py-1 font-mono text-[11px] text-[var(--color-cyan)]">
                  <Sparkles
                    className="h-3 w-3 text-[var(--color-accent)]"
                    strokeWidth={1.75}
                  />
                  <span>
                    {queryMode === 'csv' ? 'CSV Analytics' : 'Grounded Research'}
                  </span>
                </div>
                <h2 className="text-xl sm:text-2xl font-medium tracking-tight text-[var(--color-ink-display)]">
                  {queryMode === 'csv'
                    ? `Analyze data in ${activeWorkspace?.name ?? 'this workspace'}`
                    : `Research in ${activeWorkspace?.name ?? 'this workspace'}`}
                </h2>
                <p className="text-sm leading-relaxed text-[var(--color-ink-secondary)]">
                  {queryMode === 'csv'
                    ? 'Ask natural-language questions over uploaded CSVs for instant charts and summaries.'
                    : 'Upload documents or CSVs to ask grounded questions with clickable citations.'}
                </p>

                {queryMode === 'rag' && docCount === 0 && (
                  <p className="pt-1 text-xs text-[var(--color-ink-secondary)]/85">
                    Add a document or CSV in the left Sources panel to begin.
                  </p>
                )}

                {queryMode === 'csv' && datasets.length === 0 && (
                  <p className="pt-1 text-xs text-[var(--color-ink-secondary)]/85">
                    Upload a <code className="font-mono text-[var(--color-cyan)]">.csv</code> file in Sources to analyze tabular data.
                  </p>
                )}
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 text-left">
                {starterPrompts.map((promptText) => (
                  <button
                    key={promptText}
                    type="button"
                    disabled={sending || csvBlocked}
                    onClick={() => void submitQuestion(promptText)}
                    className="rounded-xl border border-[var(--color-border-subtle)] bg-[var(--color-bg-card)] hover:border-[var(--color-border-strong)] hover:-translate-y-0.5 disabled:opacity-50 disabled:hover:translate-y-0 p-3.5 text-xs leading-relaxed text-[var(--color-ink-primary)] hover:text-[var(--color-ink-display)] transition-all duration-150"
                  >
                    {promptText}
                  </button>
                ))}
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
                          <div className="flex items-center gap-2 min-w-0">
                            {msg.standalone_query && (
                              <span
                                title={`Standalone retrieval query: ${msg.standalone_query}`}
                                className="truncate max-w-[200px] font-mono text-[10px] text-[var(--color-ink-secondary)]"
                              >
                                Query: {msg.standalone_query}
                              </span>
                            )}
                            {msg.citations.length > 0 && (
                              <button
                                type="button"
                                aria-pressed={Boolean(showMarkersByMsgId[msg.id])}
                                onClick={() =>
                                  setShowMarkersByMsgId((prev) => ({
                                    ...prev,
                                    [msg.id]: !prev[msg.id],
                                  }))
                                }
                                className={`shrink-0 rounded-full border px-2 py-0.5 font-mono text-[10px] transition-colors duration-150 ${
                                  showMarkersByMsgId[msg.id]
                                    ? 'border-[var(--color-accent)] bg-[var(--color-accent-soft)] text-[var(--color-accent)]'
                                    : 'border-[var(--color-border)] bg-transparent text-[var(--color-ink-secondary)] hover:border-[var(--color-border-strong)] hover:text-[var(--color-ink-display)]'
                                }`}
                              >
                                {showMarkersByMsgId[msg.id]
                                  ? 'Hide markers'
                                  : 'Show markers'}
                              </button>
                            )}
                          </div>
                        </div>

                        <MarkdownMessage
                          content={msg.content}
                          citations={msg.citations}
                          showMarkers={Boolean(showMarkersByMsgId[msg.id])}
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

      {/* Unified Floating Composer Dock */}
      <div className="px-4 sm:px-6 pb-4 pt-2 shrink-0">
        <div className="mx-auto max-w-3xl space-y-2">
          {error && (
            <div
              role="alert"
              className="flex items-start justify-between gap-2 rounded-xl border border-[var(--color-accent-border)] bg-[var(--color-accent-soft)] px-3 py-2 text-xs text-[var(--color-accent)]"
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

          <form
            onSubmit={handleFormSubmit}
            className="w-full rounded-2xl border border-[var(--color-border)] bg-[var(--color-bg-composer)] focus-within:border-[var(--color-border-strong)] transition-colors duration-150"
          >
            <textarea
              rows={2}
              value={draft}
              disabled={sending || !activeWorkspaceId || csvBlocked}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={handleTextareaKeyDown}
              placeholder={
                queryMode === 'csv'
                  ? activeDataset
                    ? `Ask to analyze ${activeDataset.name}...`
                    : 'Upload a .csv dataset in Sources first...'
                  : 'Ask a question grounded in your workspace sources...'
              }
              aria-label="Research question"
              className="w-full bg-transparent px-4 pt-3 pb-1.5 text-sm text-[var(--color-ink-display)] placeholder:text-[var(--color-ink-secondary)]/60 focus:outline-none resize-none disabled:opacity-60"
            />

            <div className="px-3 pb-2.5 pt-1 flex flex-wrap items-center justify-between gap-2">
              {/* Mode Pills & CSV Dataset Picker */}
              <div className="flex flex-wrap items-center gap-2 min-w-0">
                <div
                  role="group"
                  aria-label="Query mode"
                  className="inline-flex items-center gap-1 rounded-full border border-[var(--color-border-subtle)] bg-[var(--color-bg-canvas)]/70 p-0.5"
                >
                  <button
                    type="button"
                    aria-pressed={queryMode === 'rag'}
                    onClick={() => handleModeChange('rag')}
                    className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 font-mono text-[11px] font-medium transition-colors duration-150 ${
                      queryMode === 'rag'
                        ? 'bg-[var(--color-bg-subtle)] text-[var(--color-cyan)]'
                        : 'text-[var(--color-ink-secondary)] hover:text-[var(--color-ink-display)]'
                    }`}
                  >
                    <FileText className="h-3 w-3" strokeWidth={1.5} />
                    <span>Documents</span>
                  </button>
                  <button
                    type="button"
                    aria-pressed={queryMode === 'csv'}
                    onClick={() => handleModeChange('csv')}
                    className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 font-mono text-[11px] font-medium transition-colors duration-150 ${
                      queryMode === 'csv'
                        ? 'bg-[var(--color-accent-soft)] text-[var(--color-accent)]'
                        : 'text-[var(--color-ink-secondary)] hover:text-[var(--color-ink-display)]'
                    }`}
                  >
                    <Database className="h-3 w-3" strokeWidth={1.5} />
                    <span>CSV</span>
                  </button>
                </div>

                {queryMode === 'csv' &&
                  (datasets.length > 0 && activeDataset ? (
                    <select
                      id="csv-dataset-select"
                      aria-label="Select CSV dataset"
                      value={activeDataset.id}
                      onChange={(e) => setSelectedDatasetId(e.target.value)}
                      className="max-w-[180px] rounded-full border border-[var(--color-border)] bg-[var(--color-bg-canvas)]/80 px-2.5 py-1 font-mono text-[11px] text-[var(--color-ink-display)] focus:outline-none focus:border-[var(--color-border-strong)]"
                    >
                      {datasets.map((ds) => (
                        <option key={ds.id} value={ds.id}>
                          {ds.name} ({ds.row_count}×{ds.column_count})
                        </option>
                      ))}
                    </select>
                  ) : (
                    <span className="font-mono text-[11px] text-[var(--color-ink-secondary)]">
                      No CSV uploaded
                    </span>
                  ))}
              </div>

              <div className="flex items-center gap-2.5 shrink-0">
                <span className="hidden sm:inline font-mono text-[10px] text-[var(--color-ink-secondary)]/65">
                  Enter to send
                </span>
                <button
                  type="submit"
                  disabled={
                    sending || !draft.trim() || !activeWorkspaceId || csvBlocked
                  }
                  aria-label="Send message"
                  className="h-8 px-3 inline-flex items-center justify-center gap-1.5 rounded-xl bg-[var(--color-accent)] hover:bg-[var(--color-accent-hover)] disabled:opacity-45 text-xs font-medium text-[var(--color-accent-ink)] transition-colors duration-150 shrink-0"
                >
                  {sending ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" strokeWidth={1.75} />
                  ) : (
                    <ArrowUp className="h-3.5 w-3.5" strokeWidth={2} />
                  )}
                  <span>{queryMode === 'csv' ? 'Analyze' : 'Send'}</span>
                </button>
              </div>
            </div>
          </form>
        </div>
      </div>
    </div>
  );
}
