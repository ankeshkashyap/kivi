import { useEffect, useRef, useState, type FormEvent } from 'react';
import gsap from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import { ArrowRight, X } from 'lucide-react';
import { useAuth } from '../hooks/useAuth';
import { useTheme } from '../hooks/useTheme';
import { ApiError } from '../lib/api';
import { ParticleLogoCanvas } from './ParticleLogoCanvas';
import { ThemeToggle } from './ThemeToggle';

gsap.registerPlugin(ScrollTrigger);

type AuthMode = 'login' | 'register';

const CHAPTERS = [
  {
    index: '01',
    title: 'Hybrid Retrieval',
    subtitle: 'Dense vectors paired with PostgreSQL full-text search',
    body: 'Every workspace indexes chunks with 384-dim BGE embeddings (pgvector HNSW) and English tsvector GIN search, fused via Reciprocal Rank Fusion and re-scored locally by a CPU cross-encoder.',
    spec: 'RRF k=60 · ms-marco-MiniLM-L6-v2',
  },
  {
    index: '02',
    title: 'Multimodal Provenance',
    subtitle: 'Server-verified page citations that cannot be fabricated',
    body: 'Low-text PDF scans run through local OCR while embedded diagrams are cached by SHA-256 content hash. Every inline [N] citation is hydrated server-side from retrieved chunks.',
    spec: 'SHA-256 visual cache · strict JSON schema',
  },
  {
    index: '03',
    title: 'Sandboxed Analytics',
    subtitle: 'Typed analytical plans compiled into read-only DuckDB',
    body: 'Natural-language questions over CSV datasets translate into schema-validated JSON plans—never raw LLM Python or arbitrary SQL—and execute inside a 256 MB memory-capped DuckDB sandbox.',
    spec: 'DuckDB 256 MB cap · 200-row limit',
  },
  {
    index: '04',
    title: 'Zero-Cost Local Core',
    subtitle: 'Built to run on a single laptop with PostgreSQL and Redis',
    body: 'Embeddings, cross-encoder reranking, OCR, and analytical execution run locally on CPU. Optional free-tier Gemini calls degrade gracefully when offline or rate-limited.',
    spec: '₹0 infrastructure · owner-isolated 404 boundaries',
  },
];

const SPEC_RAIL = [
  'PostgreSQL + pgvector Hybrid RRF',
  'Local Cross-Encoder Reranking',
  'Sandboxed DuckDB CSV Engine',
  '₹0 Local-First Architecture',
];

export function LandingPage() {
  const { login, register, loginWithGoogle, oauthError, clearOAuthError } =
    useAuth();
  const { theme } = useTheme();
  const rootRef = useRef<HTMLDivElement | null>(null);
  const modalCardRef = useRef<HTMLDivElement | null>(null);

  const [authOpen, setAuthOpen] = useState(() => Boolean(oauthError));
  const [mode, setMode] = useState<AuthMode>('login');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const visibleError = errorMsg ?? oauthError;

  const closeAuth = () => {
    setAuthOpen(false);
    setErrorMsg(null);
    clearOAuthError();
  };

  useEffect(() => {
    const mm = gsap.matchMedia();
    const ctx = gsap.context(() => {
      mm.add('(prefers-reduced-motion: no-preference)', () => {
        gsap.from('.hero-reveal', {
          y: 16,
          opacity: 0,
          duration: 0.6,
          stagger: 0.1,
          ease: 'power2.out',
          clearProps: 'transform,opacity',
        });

        gsap.utils.toArray<HTMLElement>('.chapter-row').forEach((row) => {
          gsap.from(row, {
            y: 22,
            opacity: 0,
            duration: 0.55,
            ease: 'power2.out',
            clearProps: 'transform,opacity',
            scrollTrigger: {
              trigger: row,
              start: 'top 86%',
              once: true,
            },
          });
        });
      });
    }, rootRef);

    return () => {
      ctx.revert();
      mm.revert();
    };
  }, []);

  useEffect(() => {
    if (!authOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setAuthOpen(false);
        setErrorMsg(null);
        clearOAuthError();
      }
    };
    window.addEventListener('keydown', onKeyDown);

    const mm = gsap.matchMedia();
    const ctx = gsap.context(() => {
      mm.add('(prefers-reduced-motion: no-preference)', () => {
        if (modalCardRef.current) {
          gsap.from(modalCardRef.current, {
            y: 14,
            opacity: 0,
            duration: 0.25,
            ease: 'power2.out',
            clearProps: 'transform,opacity',
          });
        }
      });
    });

    return () => {
      window.removeEventListener('keydown', onKeyDown);
      ctx.revert();
      mm.revert();
    };
  }, [authOpen, clearOAuthError]);

  const openAuth = (nextMode: AuthMode) => {
    setMode(nextMode);
    setErrorMsg(null);
    clearOAuthError();
    setAuthOpen(true);
  };

  const handleSubmit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    setErrorMsg(null);
    clearOAuthError();

    const trimmedEmail = email.trim();
    if (!trimmedEmail || !trimmedEmail.includes('@')) {
      setErrorMsg('Enter a valid email address.');
      return;
    }
    if (mode === 'register' && password.length < 8) {
      setErrorMsg('Password must be at least 8 characters.');
      return;
    }
    if (!password) {
      setErrorMsg('Enter your password.');
      return;
    }

    setSubmitting(true);
    try {
      if (mode === 'login') {
        await login(trimmedEmail, password);
      } else {
        await register(trimmedEmail, password);
      }
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setErrorMsg(err.message);
      } else {
        setErrorMsg('Authentication failed. Please try again.');
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div
      ref={rootRef}
      className="min-h-screen surface-concrete text-[var(--color-ink-primary)]"
    >
      {/* Smoked Architectural Glass Top Bar */}
      <header className="sticky top-0 z-30 h-[52px] border-b surface-smoked-glass px-6">
        <div className="max-w-7xl mx-auto h-full flex items-center justify-between">
          <a href="#top" className="flex items-center gap-2.5">
            <img src="/logo.png" alt="Kivi" className="h-6 w-6 object-contain" />
            <span className="text-[15px] font-medium tracking-tight text-[var(--color-ink-display)]">
              Kivi
            </span>
          </a>

          <nav
            className="hidden md:flex items-center gap-8 text-[13px] text-[var(--color-ink-secondary)]"
            aria-label="Landing sections"
          >
            <a
              href="#architecture"
              className="hover:text-[var(--color-cyan)] transition-colors"
            >
              Architecture
            </a>
            <a
              href="#capabilities"
              className="hover:text-[var(--color-cyan)] transition-colors"
            >
              Capabilities
            </a>
            <a
              href="#zero-cost"
              className="hover:text-[var(--color-cyan)] transition-colors"
            >
              Zero-Cost Stack
            </a>
          </nav>

          <div className="flex items-center gap-2.5">
            <ThemeToggle />
            <button
              type="button"
              onClick={() => openAuth('login')}
              className="px-3 py-1.5 text-[13px] font-medium text-[var(--color-ink-primary)] hover:text-[var(--color-cyan)] transition-colors"
            >
              Sign in
            </button>
            <button
              type="button"
              onClick={() => openAuth('register')}
              className="inline-flex items-center gap-1.5 rounded-[var(--control-radius)] bg-[var(--color-accent)] hover:bg-[var(--color-accent-hover)] px-3.5 py-1.5 text-[13px] font-medium text-[var(--color-accent-ink)] transition-colors"
            >
              <span>Enter Workspace</span>
              <ArrowRight className="h-3.5 w-3.5" strokeWidth={1.75} />
            </button>
          </div>
        </div>
      </header>

      {/* Gallery-Minimal Cast Concrete Hero — Centered Colossal 3D Sculpture */}
      <section
        id="top"
        className="relative h-[calc(100vh-52px)] min-h-[560px] flex flex-col justify-end overflow-hidden surface-concrete"
      >
        {/* Full-bleed centered 90,000-grain WebGL sculpture */}
        <ParticleLogoCanvas logoSrc="/logo.png" className="z-0" />

        {/* Editorial Corner Framing along bottom edges only */}
        <div className="pointer-events-none relative z-10 max-w-7xl w-full mx-auto px-6 pb-8 sm:pb-10 flex flex-col sm:flex-row sm:items-end justify-between gap-6">
          {/* Bottom-left: Tight 2-line display headline */}
          <h1 className="hero-reveal max-w-[380px] text-2xl sm:text-3xl lg:text-[34px] font-medium tracking-tight leading-[1.15] text-[var(--color-ink-display)]">
            Research grounded in{' '}
            <span className="font-serif italic font-normal text-[var(--color-accent)]">
              verifiable
            </span>{' '}
            evidence
          </h1>

          {/* Bottom-right: Micro-caption + inline workspace entry */}
          <div className="hero-reveal pointer-events-auto text-left sm:text-right max-w-[290px]">
            <p className="font-mono text-[11px] leading-relaxed text-[var(--color-ink-secondary)]">
              90,000 points of light. Move through Kivi and watch it return.
            </p>
            <button
              type="button"
              onClick={() => openAuth('login')}
              className="mt-2 inline-flex items-center gap-1.5 font-mono text-xs font-medium text-[var(--color-cyan)] hover:text-[var(--color-accent)] transition-colors"
            >
              <span>Enter Workspace</span>
              <ArrowRight className="h-3.5 w-3.5" strokeWidth={1.75} />
            </button>
          </div>
        </div>
      </section>

      {/* Below-the-Fold Editorial Report on Charcoal Archival Paper */}
      <section
        id="architecture"
        className="surface-paper border-t border-[var(--color-border)]"
      >
        {/* Spec Rail relocated to top edge of below-the-fold report */}
        <div className="border-b border-[var(--color-border)]">
          <div className="max-w-7xl mx-auto px-6 py-4 grid grid-cols-2 lg:grid-cols-4 gap-4">
            {SPEC_RAIL.map((spec, idx) => (
              <div
                key={spec}
                className="flex items-center gap-2.5 font-mono text-xs text-[var(--color-ink-primary)]"
              >
                <span className="text-[var(--color-accent)]">
                  0{idx + 1}
                </span>
                <span>{spec}</span>
              </div>
            ))}
          </div>
        </div>

        <div className="max-w-7xl mx-auto px-6 py-20 lg:py-28">
          <div
            id="capabilities"
            className="mb-12 flex flex-col sm:flex-row sm:items-end justify-between gap-4 border-b border-[var(--color-border)] pb-6"
          >
            <div>
              <p className="font-mono text-xs text-[var(--color-cyan)] mb-2">
                System Architecture
              </p>
              <h2 className="text-2xl sm:text-3xl font-medium tracking-tight text-[var(--color-ink-display)]">
                Built for{' '}
                <span className="font-serif italic font-normal text-[var(--color-accent)]">
                  inspectable
                </span>{' '}
                answers
              </h2>
            </div>
            <p className="max-w-sm text-sm text-[var(--color-ink-secondary)]">
              Every stage from ingestion to citation verification is deterministic,
              isolated per workspace, and measurable.
            </p>
          </div>

          <div className="divide-y divide-[var(--color-border)] border-b border-[var(--color-border)]">
            {CHAPTERS.map((ch) => (
              <article
                key={ch.index}
                id={ch.index === '04' ? 'zero-cost' : undefined}
                className="chapter-row py-8 lg:py-10 grid grid-cols-1 lg:grid-cols-12 gap-6 items-start"
              >
                <div className="lg:col-span-2 font-mono text-sm text-[var(--color-accent)]">
                  {ch.index} /
                </div>
                <div className="lg:col-span-4">
                  <h3 className="text-xl font-medium text-[var(--color-ink-display)]">
                    {ch.title}
                  </h3>
                  <p className="mt-1 text-sm text-[var(--color-ink-secondary)]">
                    {ch.subtitle}
                  </p>
                </div>
                <div className="lg:col-span-6 space-y-3">
                  <p className="text-[15px] leading-relaxed text-[var(--color-ink-primary)]">
                    {ch.body}
                  </p>
                  <p className="font-mono text-xs text-[var(--color-ink-secondary)]">
                    {ch.spec}
                  </p>
                </div>
              </article>
            ))}
          </div>
        </div>
      </section>

      {/* Minimal Concrete Closing Banner */}
      <footer className="border-t border-[var(--color-border)] surface-concrete">
        <div className="max-w-7xl mx-auto px-6 py-14 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-6">
          <div>
            <h2 className="text-2xl font-medium tracking-tight text-[var(--color-ink-display)]">
              Ready to query your{' '}
              <span className="font-serif italic font-normal text-[var(--color-accent)]">
                workspace
              </span>
            </h2>
            <p className="mt-1 text-sm text-[var(--color-ink-secondary)]">
              Sign in or create a local account to upload documents and CSV datasets.
            </p>
          </div>
          <button
            type="button"
            onClick={() => openAuth('login')}
            className="inline-flex items-center gap-2 rounded-[var(--control-radius)] bg-[var(--color-accent)] hover:bg-[var(--color-accent-hover)] px-5 py-2.5 text-sm font-medium text-[var(--color-accent-ink)] transition-colors shrink-0"
          >
            <span>Open Research Workspace</span>
            <ArrowRight className="h-4 w-4" strokeWidth={1.75} />
          </button>
        </div>
      </footer>

      {/* Smoked Architectural Glass Auth Modal */}
      {authOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-[#0a0b0c]/80 backdrop-blur-xs p-4"
          role="dialog"
          aria-modal="true"
          aria-labelledby="auth-modal-title"
          onClick={(e) => {
            if (e.target === e.currentTarget) closeAuth();
          }}
        >
          <div
            ref={modalCardRef}
            className="w-full max-w-md rounded-[var(--panel-radius)] border surface-smoked-glass p-6"
          >
            <div className="flex items-center justify-between mb-5">
              <div className="flex items-center gap-2">
                <img src="/logo.png" alt="Kivi" className="h-5 w-5 object-contain" />
                <h2
                  id="auth-modal-title"
                  className="text-base font-medium text-[var(--color-ink-display)]"
                >
                  {mode === 'login' ? 'Sign in to Kivi' : 'Create Kivi account'}
                </h2>
              </div>
              <button
                type="button"
                onClick={closeAuth}
                aria-label="Close authentication modal"
                className="p-1 text-[var(--color-ink-secondary)] hover:text-[var(--color-cyan)] transition-colors"
              >
                <X className="h-4 w-4" strokeWidth={1.5} />
              </button>
            </div>

            {/* Mode Tabs */}
            <div className="grid grid-cols-2 gap-1 p-1 mb-5 rounded-[var(--control-radius)] border border-[var(--color-border)] bg-[var(--color-bg-canvas)]/90">
              <button
                type="button"
                onClick={() => {
                  setMode('login');
                  setErrorMsg(null);
                  clearOAuthError();
                }}
                className={`py-1.5 text-xs font-medium rounded-[2px] transition-colors ${
                  mode === 'login'
                    ? 'bg-[var(--color-bg-subtle)] text-[var(--color-ink-display)] border border-[var(--color-border-strong)]'
                    : 'text-[var(--color-ink-secondary)] hover:text-[var(--color-ink-display)]'
                }`}
              >
                Sign in
              </button>
              <button
                type="button"
                onClick={() => {
                  setMode('register');
                  setErrorMsg(null);
                  clearOAuthError();
                }}
                className={`py-1.5 text-xs font-medium rounded-[2px] transition-colors ${
                  mode === 'register'
                    ? 'bg-[var(--color-bg-subtle)] text-[var(--color-ink-display)] border border-[var(--color-border-strong)]'
                    : 'text-[var(--color-ink-secondary)] hover:text-[var(--color-ink-display)]'
                }`}
              >
                Create account
              </button>
            </div>

            {visibleError && (
              <div
                role="alert"
                className="mb-4 rounded-[var(--control-radius)] border border-[var(--color-accent-border)] bg-[var(--color-accent-soft)] px-3 py-2 text-xs text-[var(--color-accent)]"
              >
                {visibleError}
              </div>
            )}

            <form onSubmit={handleSubmit} className="space-y-4" noValidate>
              <div>
                <label
                  htmlFor="auth-email"
                  className="block text-xs font-medium text-[var(--color-ink-primary)] mb-1.5"
                >
                  Email
                </label>
                <input
                  id="auth-email"
                  type="email"
                  autoComplete="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="researcher@example.com"
                  className="w-full rounded-[var(--control-radius)] border border-[var(--color-border)] bg-[var(--color-bg-canvas)]/90 px-3 py-2 text-sm text-[var(--color-ink-display)] placeholder:text-[var(--color-ink-secondary)]/70 focus:outline-none focus:border-[var(--color-accent)]"
                />
              </div>

              <div>
                <label
                  htmlFor="auth-password"
                  className="block text-xs font-medium text-[var(--color-ink-primary)] mb-1.5"
                >
                  Password
                </label>
                <input
                  id="auth-password"
                  type="password"
                  autoComplete={
                    mode === 'login' ? 'current-password' : 'new-password'
                  }
                  required
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder={
                    mode === 'login' ? 'Enter password' : 'Minimum 8 characters'
                  }
                  className="w-full rounded-[var(--control-radius)] border border-[var(--color-border)] bg-[var(--color-bg-canvas)]/90 px-3 py-2 text-sm text-[var(--color-ink-display)] placeholder:text-[var(--color-ink-secondary)]/70 focus:outline-none focus:border-[var(--color-accent)]"
                />
              </div>

              <button
                type="submit"
                disabled={submitting}
                className="w-full inline-flex items-center justify-center gap-2 rounded-[var(--control-radius)] bg-[var(--color-accent)] hover:bg-[var(--color-accent-hover)] disabled:opacity-60 px-4 py-2 text-sm font-medium text-[var(--color-accent-ink)] transition-colors"
              >
                <span>
                  {submitting
                    ? mode === 'login'
                      ? 'Signing in...'
                      : 'Creating account...'
                    : mode === 'login'
                      ? 'Sign in'
                      : 'Create account'}
                </span>
                <ArrowRight className="h-4 w-4" strokeWidth={1.75} />
              </button>
            </form>

            {/* Hairline Divider */}
            <div className="my-4 flex items-center gap-3">
              <div className="h-px flex-1 bg-[var(--color-border)]" />
              <span className="font-mono text-[11px] uppercase tracking-wider text-[var(--color-ink-secondary)]">
                or
              </span>
              <div className="h-px flex-1 bg-[var(--color-border)]" />
            </div>

            {/* Official Google OAuth CTA (adapts to Light/Dark theme) */}
            <button
              type="button"
              onClick={loginWithGoogle}
              disabled={submitting}
              className={`w-full inline-flex items-center justify-center gap-2.5 rounded-[var(--control-radius)] disabled:opacity-60 px-4 py-2 text-sm font-medium transition-colors ${
                theme === 'light'
                  ? 'border border-black/15 bg-white hover:bg-[#F8F8F8] text-[#181A1D]'
                  : 'border border-[#8e918f]/40 bg-[#131314] hover:bg-[#1e1e20] text-[#E3E3E3]'
              }`}
            >
              <svg
                width="18"
                height="18"
                viewBox="0 0 24 24"
                aria-hidden="true"
                className="shrink-0"
              >
                <path
                  fill="#4285F4"
                  d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z"
                />
                <path
                  fill="#34A853"
                  d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z"
                />
                <path
                  fill="#FBBC05"
                  d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.07H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.93l2.85-2.22.81-.62z"
                />
                <path
                  fill="#EA4335"
                  d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.07l3.66 2.84c.87-2.6 3.3-4.53 6.16-4.53z"
                />
              </svg>
              <span>Continue with Google</span>
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
