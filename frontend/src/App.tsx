import { LandingPage } from './components/LandingPage';
import { AuthProvider } from './context/AuthContext';
import { useAuth } from './hooks/useAuth';

function AppShell() {
  const { isAuthenticated, isBooting, user, logout } = useAuth();

  if (isBooting) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-[var(--color-bg-canvas)] text-[var(--color-ink-secondary)] text-sm font-mono">
        Loading workspace session...
      </div>
    );
  }

  if (!isAuthenticated) {
    return <LandingPage />;
  }

  return (
    <main className="min-h-screen flex flex-col items-center justify-center gap-4 surface-concrete text-[var(--color-ink-primary)] p-6">
      <img src="/logo.png" alt="Kivi mark" className="h-10 w-10 object-contain" />
      <h1 className="text-lg font-medium tracking-tight text-[var(--color-ink-display)]">
        Authenticated Workspace Shell (Subgoal 3 Next)
      </h1>
      <p className="text-sm font-mono text-[var(--color-ink-secondary)]">
        {user?.email ?? 'Researcher'}
      </p>
      <button
        type="button"
        onClick={logout}
        className="px-3.5 py-1.5 text-sm rounded-[var(--control-radius)] border border-[var(--color-border)] surface-paper hover:border-[var(--color-cyan)] text-[var(--color-ink-display)] transition-colors"
      >
        Sign out
      </button>
    </main>
  );
}

export function App() {
  return (
    <AuthProvider>
      <AppShell />
    </AuthProvider>
  );
}

export default App;
