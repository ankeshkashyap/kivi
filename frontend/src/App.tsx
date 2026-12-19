import { LandingPage } from './components/LandingPage';
import { WorkspaceLayout } from './components/WorkspaceLayout';
import { AuthProvider } from './context/AuthContext';
import { ThemeProvider } from './context/ThemeContext';
import { WorkspaceProvider } from './context/WorkspaceContext';
import { useAuth } from './hooks/useAuth';

function AppShell() {
  const { isAuthenticated, isBooting, user } = useAuth();

  if (isBooting) {
    return (
      <div className="min-h-screen flex items-center justify-center surface-concrete text-[var(--color-ink-secondary)] text-sm font-mono">
        Loading workspace session...
      </div>
    );
  }

  if (!isAuthenticated) {
    return <LandingPage />;
  }

  return (
    <WorkspaceProvider key={user?.email ?? 'anon'}>
      <WorkspaceLayout />
    </WorkspaceProvider>
  );
}

export function App() {
  return (
    <ThemeProvider>
      <AuthProvider>
        <AppShell />
      </AuthProvider>
    </ThemeProvider>
  );
}

export default App;
