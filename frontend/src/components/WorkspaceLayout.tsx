import { useEffect, useRef, useState, type FormEvent } from 'react';
import {
  AlertCircle,
  Check,
  ChevronDown,
  Database,
  FileSearch,
  FileText,
  FolderPlus,
  LogOut,
  MessageSquare,
  PanelRight,
  Plus,
  RefreshCw,
  Trash2,
  X,
} from 'lucide-react';
import { useAuth } from '../hooks/useAuth';
import { useWorkspace } from '../hooks/useWorkspace';
import { ApiError } from '../lib/api';
import type { WorkspaceResponse } from '../types/api';

type MobilePane = 'sources' | 'research' | 'evidence';

export function WorkspaceLayout() {
  const { user, logout } = useAuth();
  const {
    workspaces,
    loading,
    error,
    activeWorkspaceId,
    activeWorkspace,
    selectedSource,
    isEvidenceOpen,
    setActiveWorkspaceId,
    toggleEvidence,
    refreshWorkspaces,
    createWorkspace,
    deleteWorkspace,
  } = useWorkspace();

  const [mobilePane, setMobilePane] = useState<MobilePane>('research');
  const [menuOpen, setMenuOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement | null>(null);

  // Create workspace modal state
  const [createOpen, setCreateOpen] = useState(false);
  const [wsName, setWsName] = useState('');
  const [wsDescription, setWsDescription] = useState('');
  const [createError, setCreateError] = useState<string | null>(null);
  const [creating, setCreating] = useState(false);

  // Delete confirmation modal state
  const [deleteTarget, setDeleteTarget] = useState<WorkspaceResponse | null>(
    null,
  );
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const [deleting, setDeleting] = useState(false);

  // Close dropdown on outside click
  useEffect(() => {
    if (!menuOpen) return;
    const onPointerDown = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    };
    window.addEventListener('mousedown', onPointerDown);
    return () => window.removeEventListener('mousedown', onPointerDown);
  }, [menuOpen]);

  // Global Escape handler for dropdown and modals
  useEffect(() => {
    if (!menuOpen && !createOpen && !deleteTarget) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      if (deleteTarget && !deleting) {
        setDeleteTarget(null);
        setDeleteError(null);
      } else if (createOpen && !creating) {
        setCreateOpen(false);
        setCreateError(null);
      } else if (menuOpen) {
        setMenuOpen(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [menuOpen, createOpen, deleteTarget, creating, deleting]);

  const openCreateModal = () => {
    setMenuOpen(false);
    setWsName('');
    setWsDescription('');
    setCreateError(null);
    setCreateOpen(true);
  };

  const handleCreateSubmit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    setCreateError(null);

    const trimmed = wsName.trim();
    if (!trimmed) {
      setCreateError('Workspace name is required.');
      return;
    }
    if (trimmed.length > 255) {
      setCreateError('Workspace name must be 255 characters or fewer.');
      return;
    }

    setCreating(true);
    try {
      await createWorkspace(trimmed, wsDescription);
      setWsName('');
      setWsDescription('');
      setCreateOpen(false);
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setCreateError(err.message);
      } else {
        setCreateError('Failed to create workspace. Please try again.');
      }
    } finally {
      setCreating(false);
    }
  };

  const handleConfirmDelete = async () => {
    if (!deleteTarget) return;
    setDeleteError(null);
    setDeleting(true);
    try {
      await deleteWorkspace(deleteTarget.id);
      setDeleteTarget(null);
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setDeleteError(err.message);
      } else {
        setDeleteError('Failed to delete workspace.');
      }
    } finally {
      setDeleting(false);
    }
  };

  const hasWorkspaces = workspaces.length > 0;

  return (
    <div className="min-h-screen flex flex-col surface-concrete text-[var(--color-ink-primary)]">
      {/* Compact Enterprise Top Navigation Bar (52px) */}
      <header className="sticky top-0 z-30 h-[52px] shrink-0 border-b border-[var(--color-border)] surface-smoked-glass px-4">
        <div className="h-full flex items-center justify-between gap-3">
          {/* Left: Brand + Workspace Switcher */}
          <div className="flex items-center gap-3 min-w-0">
            <div className="flex items-center gap-2 shrink-0">
              <img
                src="/logo.png"
                alt="Kivi"
                className="h-5 w-5 object-contain"
              />
              <span className="text-sm font-medium tracking-tight text-[var(--color-ink-display)]">
                Kivi
              </span>
            </div>

            <span
              aria-hidden="true"
              className="h-4 w-px bg-[var(--color-border)] shrink-0"
            />

            {/* Workspace Dropdown */}
            <div ref={menuRef} className="relative min-w-0">
              <button
                type="button"
                onClick={() => setMenuOpen((prev) => !prev)}
                aria-expanded={menuOpen}
                aria-haspopup="listbox"
                disabled={loading && !hasWorkspaces}
                className="inline-flex items-center gap-2 max-w-[220px] sm:max-w-[280px] rounded-[var(--control-radius)] border border-[var(--color-border)] bg-[var(--color-bg-canvas)]/90 hover:border-[var(--color-border-strong)] px-2.5 py-1 text-xs font-medium text-[var(--color-ink-display)] transition-colors duration-150"
              >
                <span className="truncate">
                  {loading && !hasWorkspaces
                    ? 'Loading workspaces...'
                    : activeWorkspace
                      ? activeWorkspace.name
                      : 'No workspace'}
                </span>
                <ChevronDown
                  className="h-3.5 w-3.5 shrink-0 text-[var(--color-ink-secondary)]"
                  strokeWidth={1.5}
                />
              </button>

              {menuOpen && (
                <div
                  role="listbox"
                  aria-label="Workspaces"
                  className="absolute left-0 mt-1.5 w-72 rounded-[var(--panel-radius)] border surface-smoked-glass py-1.5 z-40"
                >
                  <div className="px-3 py-1 flex items-center justify-between border-b border-[var(--color-border)]">
                    <span className="font-mono text-[11px] text-[var(--color-ink-secondary)]">
                      Workspaces ({workspaces.length})
                    </span>
                    <button
                      type="button"
                      onClick={openCreateModal}
                      className="inline-flex items-center gap-1 font-mono text-[11px] font-medium text-[var(--color-accent)] hover:text-[var(--color-accent-hover)] transition-colors duration-150"
                    >
                      <Plus className="h-3 w-3" strokeWidth={1.75} />
                      <span>New Workspace</span>
                    </button>
                  </div>

                  {workspaces.length === 0 ? (
                    <div className="px-3 py-3 text-xs text-[var(--color-ink-secondary)]">
                      No workspaces created yet.
                    </div>
                  ) : (
                    <div className="max-h-60 overflow-y-auto py-1">
                      {workspaces.map((ws) => {
                        const isActive = ws.id === activeWorkspaceId;
                        return (
                          <div
                            key={ws.id}
                            className={`group flex items-center justify-between gap-2 px-3 py-1.5 transition-colors duration-150 ${
                              isActive
                                ? 'bg-[var(--color-bg-subtle)] text-[var(--color-ink-display)]'
                                : 'text-[var(--color-ink-primary)] hover:bg-[var(--color-bg-elevated)]'
                            }`}
                          >
                            <button
                              type="button"
                              role="option"
                              aria-selected={isActive}
                              onClick={() => {
                                setActiveWorkspaceId(ws.id);
                                setMenuOpen(false);
                              }}
                              className="flex-1 min-w-0 flex items-center gap-2 text-left text-xs"
                            >
                              <span className="w-3.5 shrink-0 flex items-center justify-center">
                                {isActive ? (
                                  <Check
                                    className="h-3.5 w-3.5 text-[var(--color-accent)]"
                                    strokeWidth={2}
                                  />
                                ) : null}
                              </span>
                              <span className="truncate font-medium">
                                {ws.name}
                              </span>
                            </button>

                            <button
                              type="button"
                              aria-label={`Delete workspace ${ws.name}`}
                              onClick={(e) => {
                                e.stopPropagation();
                                setMenuOpen(false);
                                setDeleteError(null);
                                setDeleteTarget(ws);
                              }}
                              className="p-1 rounded-[2px] text-[var(--color-ink-secondary)] hover:text-[var(--color-accent)] transition-colors duration-150 shrink-0"
                            >
                              <Trash2 className="h-3.5 w-3.5" strokeWidth={1.5} />
                            </button>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              )}
            </div>

            {hasWorkspaces && (
              <button
                type="button"
                onClick={openCreateModal}
                className="hidden sm:inline-flex items-center gap-1 rounded-[var(--control-radius)] bg-[var(--color-accent)] hover:bg-[var(--color-accent-hover)] px-2.5 py-1 text-xs font-medium text-[var(--color-accent-ink)] transition-colors duration-150 shrink-0"
              >
                <Plus className="h-3.5 w-3.5" strokeWidth={1.75} />
                <span>New Workspace</span>
              </button>
            )}
          </div>

          {/* Right: Evidence Toggle, User Email, Sign Out */}
          <div className="flex items-center gap-2.5 shrink-0">
            {hasWorkspaces && (
              <button
                type="button"
                onClick={toggleEvidence}
                aria-pressed={isEvidenceOpen}
                title={
                  isEvidenceOpen
                    ? 'Hide evidence viewer'
                    : 'Show evidence viewer'
                }
                className={`hidden lg:inline-flex items-center gap-1.5 rounded-[var(--control-radius)] border px-2.5 py-1 text-xs font-medium transition-colors duration-150 ${
                  isEvidenceOpen
                    ? 'border-[var(--color-border-strong)] bg-[var(--color-bg-subtle)] text-[var(--color-cyan)]'
                    : 'border-[var(--color-border)] bg-transparent text-[var(--color-ink-secondary)] hover:text-[var(--color-ink-display)]'
                }`}
              >
                <PanelRight className="h-3.5 w-3.5" strokeWidth={1.5} />
                <span>Evidence</span>
              </button>
            )}

            <span className="hidden md:inline font-mono text-xs text-[var(--color-ink-secondary)] max-w-[200px] truncate">
              {user?.email ?? 'Researcher'}
            </span>

            <button
              type="button"
              onClick={logout}
              className="inline-flex items-center gap-1.5 rounded-[var(--control-radius)] border border-[var(--color-border)] bg-transparent hover:border-[var(--color-border-strong)] px-2.5 py-1 text-xs font-medium text-[var(--color-ink-primary)] hover:text-[var(--color-ink-display)] transition-colors duration-150"
            >
              <LogOut className="h-3.5 w-3.5" strokeWidth={1.5} />
              <span>Sign out</span>
            </button>
          </div>
        </div>
      </header>

      {/* Main Content Area */}
      {loading && !hasWorkspaces ? (
        <main className="flex-1 flex items-center justify-center p-6">
          <div className="font-mono text-xs text-[var(--color-ink-secondary)]">
            Loading research workspaces...
          </div>
        </main>
      ) : error && !hasWorkspaces ? (
        <main className="flex-1 flex items-center justify-center p-6">
          <div className="w-full max-w-md rounded-[var(--panel-radius)] border border-[var(--color-accent-border)] surface-paper p-6 space-y-4">
            <div className="flex items-start gap-2.5 text-sm text-[var(--color-accent)]">
              <AlertCircle className="h-4 w-4 mt-0.5 shrink-0" strokeWidth={1.75} />
              <span>{error}</span>
            </div>
            <button
              type="button"
              onClick={() => void refreshWorkspaces()}
              className="inline-flex items-center gap-1.5 rounded-[var(--control-radius)] border border-[var(--color-border-strong)] px-3.5 py-1.5 text-xs font-medium text-[var(--color-ink-display)] hover:border-[var(--color-cyan)] transition-colors duration-150"
            >
              <RefreshCw className="h-3.5 w-3.5" strokeWidth={1.5} />
              <span>Retry</span>
            </button>
          </div>
        </main>
      ) : !hasWorkspaces ? (
        /* Zero-Workspace Onboarding State */
        <main className="flex-1 flex items-center justify-center p-6">
          <section
            aria-labelledby="onboarding-title"
            className="w-full max-w-lg rounded-[var(--panel-radius)] border border-[var(--color-border)] surface-paper p-6 sm:p-8"
          >
            <div className="flex items-center gap-2.5 mb-2 font-mono text-xs text-[var(--color-cyan)]">
              <FolderPlus className="h-4 w-4 text-[var(--color-accent)]" strokeWidth={1.75} />
              <span>Workspace Onboarding</span>
            </div>
            <h1
              id="onboarding-title"
              className="text-xl font-medium tracking-tight text-[var(--color-ink-display)]"
            >
              Create your first research workspace
            </h1>
            <p className="mt-1.5 text-sm text-[var(--color-ink-secondary)] leading-relaxed">
              Workspaces keep documents, webpages, CSV datasets, and citation
              history strictly isolated to your account.
            </p>

            {createError && (
              <div
                role="alert"
                className="mt-4 rounded-[var(--control-radius)] border border-[var(--color-accent-border)] bg-[var(--color-accent-soft)] px-3 py-2 text-xs text-[var(--color-accent)]"
              >
                {createError}
              </div>
            )}

            <form onSubmit={handleCreateSubmit} className="mt-5 space-y-4" noValidate>
              <div>
                <label
                  htmlFor="onboarding-ws-name"
                  className="block text-xs font-medium text-[var(--color-ink-primary)] mb-1.5"
                >
                  Workspace name
                </label>
                <input
                  id="onboarding-ws-name"
                  type="text"
                  required
                  maxLength={255}
                  value={wsName}
                  onChange={(e) => setWsName(e.target.value)}
                  placeholder="e.g. Q4 Clinical Trial Audit"
                  className="w-full rounded-[var(--control-radius)] border border-[var(--color-border)] bg-[var(--color-bg-canvas)] px-3 py-2 text-sm text-[var(--color-ink-display)] placeholder:text-[var(--color-ink-secondary)]/65 focus:outline-none focus:border-[var(--color-accent)]"
                />
              </div>

              <div>
                <label
                  htmlFor="onboarding-ws-desc"
                  className="block text-xs font-medium text-[var(--color-ink-primary)] mb-1.5"
                >
                  Description{' '}
                  <span className="text-[var(--color-ink-secondary)] font-normal">
                    (optional)
                  </span>
                </label>
                <textarea
                  id="onboarding-ws-desc"
                  rows={2}
                  value={wsDescription}
                  onChange={(e) => setWsDescription(e.target.value)}
                  placeholder="Scope, corpus focus, or analytical objective"
                  className="w-full rounded-[var(--control-radius)] border border-[var(--color-border)] bg-[var(--color-bg-canvas)] px-3 py-2 text-sm text-[var(--color-ink-display)] placeholder:text-[var(--color-ink-secondary)]/65 focus:outline-none focus:border-[var(--color-accent)] resize-none"
                />
              </div>

              <button
                type="submit"
                disabled={creating}
                className="inline-flex items-center justify-center gap-2 rounded-[var(--control-radius)] bg-[var(--color-accent)] hover:bg-[var(--color-accent-hover)] disabled:opacity-60 px-4 py-2 text-sm font-medium text-[var(--color-accent-ink)] transition-colors duration-150"
              >
                <Plus className="h-4 w-4" strokeWidth={1.75} />
                <span>{creating ? 'Creating workspace...' : 'Create workspace'}</span>
              </button>
            </form>
          </section>
        </main>
      ) : (
        /* Authenticated Three-Pane Enterprise Research Shell */
        <div className="flex-1 flex flex-col h-[calc(100vh-52px)] overflow-hidden">
          {/* Responsive Narrow Viewport Segmented Switcher */}
          <div
            role="tablist"
            aria-label="Workspace panes"
            className="lg:hidden grid grid-cols-3 border-b border-[var(--color-border)] surface-paper shrink-0"
          >
            {(
              [
                { id: 'sources', label: 'Sources' },
                { id: 'research', label: 'Research' },
                { id: 'evidence', label: 'Evidence' },
              ] as const
            ).map((tab) => {
              const active = mobilePane === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  onClick={() => setMobilePane(tab.id)}
                  className={`py-2 text-xs font-medium border-b-2 transition-colors duration-150 ${
                    active
                      ? 'border-[var(--color-accent)] text-[var(--color-ink-display)] bg-[var(--color-bg-subtle)]'
                      : 'border-transparent text-[var(--color-ink-secondary)] hover:text-[var(--color-ink-primary)]'
                  }`}
                >
                  {tab.label}
                </button>
              );
            })}
          </div>

          <div className="flex-1 flex min-h-0 overflow-hidden">
            {/* Left Pane: Document Explorer Slot */}
            <aside
              aria-label="Document explorer"
              className={`${
                mobilePane === 'sources' ? 'flex' : 'hidden'
              } lg:flex flex-col w-full lg:w-[280px] xl:w-[310px] shrink-0 border-r border-[var(--color-border)] surface-paper min-h-0 overflow-hidden`}
            >
              <div className="h-10 px-4 border-b border-[var(--color-border)] flex items-center justify-between shrink-0">
                <div className="flex items-center gap-2">
                  <FileText
                    className="h-3.5 w-3.5 text-[var(--color-cyan)]"
                    strokeWidth={1.5}
                  />
                  <h2 className="text-xs font-medium tracking-wide uppercase text-[var(--color-ink-display)]">
                    Sources
                  </h2>
                </div>
                <span className="font-mono text-[11px] text-[var(--color-ink-secondary)]">
                  Subgoal 4
                </span>
              </div>

              <div className="flex-1 overflow-y-auto p-4 space-y-3">
                <div className="rounded-[var(--panel-radius)] border border-[var(--color-border)] bg-[var(--color-bg-canvas)]/70 p-3.5 space-y-2">
                  <p className="font-mono text-[11px] text-[var(--color-cyan)]">
                    Document Explorer Slot
                  </p>
                  <p className="text-xs leading-relaxed text-[var(--color-ink-secondary)]">
                    Multi-source uploads (PDF, DOCX, PPTX, TXT, MD), webpage
                    ingestion, CSV dataset inspection, and smart 3s Celery job
                    polling attach here in Subgoal 4.
                  </p>
                </div>
              </div>
            </aside>

            {/* Center Pane: AI Conversation & CSV Analytics Frame */}
            <main
              aria-label="Research conversation and analytics"
              className={`${
                mobilePane === 'research' ? 'flex' : 'hidden'
              } lg:flex flex-1 min-w-0 flex-col surface-concrete min-h-0 overflow-hidden`}
            >
              <div className="px-5 py-3 border-b border-[var(--color-border)] surface-paper flex items-center justify-between gap-4 shrink-0">
                <div className="min-w-0">
                  <h1 className="text-sm font-medium text-[var(--color-ink-display)] truncate">
                    {activeWorkspace?.name}
                  </h1>
                  {activeWorkspace?.description && (
                    <p className="text-xs text-[var(--color-ink-secondary)] truncate mt-0.5">
                      {activeWorkspace.description}
                    </p>
                  )}
                </div>

                <div className="flex items-center gap-2 shrink-0">
                  {selectedSource && (
                    <span className="inline-flex items-center gap-1.5 rounded-[var(--control-radius)] border border-[var(--color-border-strong)] px-2 py-0.5 font-mono text-[11px] text-[var(--color-cyan)]">
                      {selectedSource.kind === 'dataset' ? (
                        <Database className="h-3 w-3" strokeWidth={1.5} />
                      ) : (
                        <FileText className="h-3 w-3" strokeWidth={1.5} />
                      )}
                      <span>{selectedSource.kind}</span>
                    </span>
                  )}
                  <span className="font-mono text-[11px] text-[var(--color-ink-secondary)]">
                    Day 13 Ready
                  </span>
                </div>
              </div>

              <div className="flex-1 overflow-y-auto p-6 flex items-center justify-center">
                <div className="w-full max-w-xl rounded-[var(--panel-radius)] border border-[var(--color-border)] surface-paper p-6 space-y-3">
                  <div className="flex items-center gap-2 font-mono text-xs text-[var(--color-cyan)]">
                    <MessageSquare
                      className="h-4 w-4 text-[var(--color-accent)]"
                      strokeWidth={1.5}
                    />
                    <span>Evidence-Grounded Research &amp; CSV Analytics</span>
                  </div>
                  <p className="text-sm leading-relaxed text-[var(--color-ink-primary)]">
                    Active workspace{' '}
                    <span className="font-medium text-[var(--color-ink-display)]">
                      {activeWorkspace?.name}
                    </span>{' '}
                    is ready. Grounded hybrid RAG conversation with inline{' '}
                    <code className="font-mono text-xs text-[var(--color-cyan)]">
                      [N]
                    </code>{' '}
                    citations and interactive DuckDB CSV chart cards wire here
                    on Day 13.
                  </p>
                </div>
              </div>
            </main>

            {/* Right Pane: Collapsible Evidence Viewer Frame */}
            <aside
              aria-label="Evidence viewer"
              className={`${
                mobilePane === 'evidence'
                  ? 'flex'
                  : isEvidenceOpen
                    ? 'hidden lg:flex'
                    : 'hidden'
              } flex-col w-full lg:w-[340px] xl:w-[380px] shrink-0 border-l border-[var(--color-border)] surface-paper min-h-0 overflow-hidden`}
            >
              <div className="h-10 px-4 border-b border-[var(--color-border)] flex items-center justify-between shrink-0">
                <div className="flex items-center gap-2">
                  <FileSearch
                    className="h-3.5 w-3.5 text-[var(--color-cyan)]"
                    strokeWidth={1.5}
                  />
                  <h2 className="text-xs font-medium tracking-wide uppercase text-[var(--color-ink-display)]">
                    Evidence
                  </h2>
                </div>
                <button
                  type="button"
                  onClick={toggleEvidence}
                  aria-label="Collapse evidence viewer"
                  className="hidden lg:inline-flex p-1 rounded-[2px] text-[var(--color-ink-secondary)] hover:text-[var(--color-ink-display)] transition-colors duration-150"
                >
                  <X className="h-3.5 w-3.5" strokeWidth={1.5} />
                </button>
              </div>

              <div className="flex-1 overflow-y-auto p-4">
                <div className="rounded-[var(--panel-radius)] border border-[var(--color-border)] bg-[var(--color-bg-canvas)]/70 p-3.5 space-y-2">
                  <p className="font-mono text-[11px] text-[var(--color-cyan)]">
                    Evidence Viewer Slot (Day 14)
                  </p>
                  <p className="text-xs leading-relaxed text-[var(--color-ink-secondary)]">
                    Clicking any verified inline citation will open the source
                    passage, bounding page preview, or visual asset directly
                    in this panel.
                  </p>
                </div>
              </div>
            </aside>
          </div>
        </div>
      )}

      {/* Create Workspace Modal */}
      {createOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-[#0a0b0c]/80 backdrop-blur-xs p-4"
          role="dialog"
          aria-modal="true"
          aria-labelledby="create-ws-title"
          onClick={(e) => {
            if (e.target === e.currentTarget && !creating) {
              setCreateOpen(false);
            }
          }}
        >
          <div className="w-full max-w-md rounded-[var(--panel-radius)] border surface-smoked-glass p-6">
            <div className="flex items-center justify-between mb-4">
              <h2
                id="create-ws-title"
                className="text-base font-medium text-[var(--color-ink-display)]"
              >
                Create workspace
              </h2>
              <button
                type="button"
                disabled={creating}
                onClick={() => setCreateOpen(false)}
                aria-label="Close create workspace modal"
                className="p-1 text-[var(--color-ink-secondary)] hover:text-[var(--color-cyan)] transition-colors duration-150"
              >
                <X className="h-4 w-4" strokeWidth={1.5} />
              </button>
            </div>

            {createError && (
              <div
                role="alert"
                className="mb-4 rounded-[var(--control-radius)] border border-[var(--color-accent-border)] bg-[var(--color-accent-soft)] px-3 py-2 text-xs text-[var(--color-accent)]"
              >
                {createError}
              </div>
            )}

            <form onSubmit={handleCreateSubmit} className="space-y-4" noValidate>
              <div>
                <label
                  htmlFor="modal-ws-name"
                  className="block text-xs font-medium text-[var(--color-ink-primary)] mb-1.5"
                >
                  Workspace name
                </label>
                <input
                  id="modal-ws-name"
                  type="text"
                  required
                  maxLength={255}
                  value={wsName}
                  onChange={(e) => setWsName(e.target.value)}
                  placeholder="e.g. Semiconductor Supply Chain"
                  className="w-full rounded-[var(--control-radius)] border border-[var(--color-border)] bg-[var(--color-bg-canvas)]/90 px-3 py-2 text-sm text-[var(--color-ink-display)] placeholder:text-[var(--color-ink-secondary)]/65 focus:outline-none focus:border-[var(--color-accent)]"
                />
              </div>

              <div>
                <label
                  htmlFor="modal-ws-desc"
                  className="block text-xs font-medium text-[var(--color-ink-primary)] mb-1.5"
                >
                  Description{' '}
                  <span className="text-[var(--color-ink-secondary)] font-normal">
                    (optional)
                  </span>
                </label>
                <textarea
                  id="modal-ws-desc"
                  rows={2}
                  value={wsDescription}
                  onChange={(e) => setWsDescription(e.target.value)}
                  placeholder="Brief scope or research question"
                  className="w-full rounded-[var(--control-radius)] border border-[var(--color-border)] bg-[var(--color-bg-canvas)]/90 px-3 py-2 text-sm text-[var(--color-ink-display)] placeholder:text-[var(--color-ink-secondary)]/65 focus:outline-none focus:border-[var(--color-accent)] resize-none"
                />
              </div>

              <div className="flex items-center justify-end gap-2 pt-1">
                <button
                  type="button"
                  disabled={creating}
                  onClick={() => setCreateOpen(false)}
                  className="rounded-[var(--control-radius)] border border-[var(--color-border)] px-3.5 py-1.5 text-xs font-medium text-[var(--color-ink-primary)] hover:border-[var(--color-border-strong)] transition-colors duration-150"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={creating}
                  className="inline-flex items-center gap-1.5 rounded-[var(--control-radius)] bg-[var(--color-accent)] hover:bg-[var(--color-accent-hover)] disabled:opacity-60 px-4 py-1.5 text-xs font-medium text-[var(--color-accent-ink)] transition-colors duration-150"
                >
                  <span>{creating ? 'Creating...' : 'Create workspace'}</span>
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* Delete Workspace Confirmation Modal */}
      {deleteTarget && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-[#0a0b0c]/80 backdrop-blur-xs p-4"
          role="dialog"
          aria-modal="true"
          aria-labelledby="delete-ws-title"
          onClick={(e) => {
            if (e.target === e.currentTarget && !deleting) {
              setDeleteTarget(null);
            }
          }}
        >
          <div className="w-full max-w-md rounded-[var(--panel-radius)] border surface-smoked-glass p-6">
            <div className="flex items-center justify-between mb-3">
              <h2
                id="delete-ws-title"
                className="text-base font-medium text-[var(--color-ink-display)]"
              >
                Delete workspace
              </h2>
              <button
                type="button"
                disabled={deleting}
                onClick={() => setDeleteTarget(null)}
                aria-label="Close delete confirmation"
                className="p-1 text-[var(--color-ink-secondary)] hover:text-[var(--color-cyan)] transition-colors duration-150"
              >
                <X className="h-4 w-4" strokeWidth={1.5} />
              </button>
            </div>

            <p className="text-sm text-[var(--color-ink-primary)] leading-relaxed">
              Delete{' '}
              <span className="font-medium text-[var(--color-ink-display)]">
                {deleteTarget.name}
              </span>
              ? All indexed documents, chunks, conversations, and CSV datasets
              inside this workspace will be permanently removed.
            </p>

            {deleteError && (
              <div
                role="alert"
                className="mt-4 rounded-[var(--control-radius)] border border-[var(--color-accent-border)] bg-[var(--color-accent-soft)] px-3 py-2 text-xs text-[var(--color-accent)]"
              >
                {deleteError}
              </div>
            )}

            <div className="mt-5 flex items-center justify-end gap-2">
              <button
                type="button"
                disabled={deleting}
                onClick={() => setDeleteTarget(null)}
                className="rounded-[var(--control-radius)] border border-[var(--color-border)] px-3.5 py-1.5 text-xs font-medium text-[var(--color-ink-primary)] hover:border-[var(--color-border-strong)] transition-colors duration-150"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={deleting}
                onClick={() => void handleConfirmDelete()}
                className="inline-flex items-center gap-1.5 rounded-[var(--control-radius)] bg-[var(--color-accent)] hover:bg-[var(--color-accent-hover)] disabled:opacity-60 px-4 py-1.5 text-xs font-medium text-[var(--color-accent-ink)] transition-colors duration-150"
              >
                <Trash2 className="h-3.5 w-3.5" strokeWidth={1.75} />
                <span>{deleting ? 'Deleting...' : 'Delete workspace'}</span>
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
