import { AuthProvider } from './context/AuthContext';
import { useAuth } from './hooks/useAuth';

function AppShell() {
  const { isAuthenticated, isBooting, user, logout } = useAuth();

  if (isBooting) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-[var(--color-bg-canvas)] text-[var(--color-ink-muted)] text-sm">
        Loading workspace session...
      </div>
    );
  }

  return (
    <main className="min-h-screen flex flex-col items-center justify-center gap-4 bg-[var(--color-bg-canvas)] text-[var(--color-ink-primary)] p-6">
      <img src="/logo.png" alt="Kivi mark" className="h-12 w-12" />
      <h1 className="text-xl font-medium tracking-tight">Kivi Research Workspace</h1>
      <p className="text-sm text-[var(--color-ink-muted)]">
        {isAuthenticated
          ? `Signed in as ${user?.email ?? 'Researcher'}`
          : 'Foundation ready — Landing Page & Auth Gate next'}
      </p>
      {isAuthenticated && (
        <button
          type="button"
          onClick={logout}
          className="px-3 py-1.5 text-sm rounded-[var(--control-radius)] border border-[var(--color-border)] bg-[var(--color-bg-surface)] hover:bg-[var(--color-bg-subtle)]"
        >
          Sign Out
        </button>
      )}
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
