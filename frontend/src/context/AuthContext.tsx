import {
  useCallback,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from 'react';
import {
  api,
  ApiError,
  setApiToken,
  setUnauthorizedHandler,
} from '../lib/api';
import {
  AuthContext,
  type AuthContextValue,
  type AuthUser,
} from './auth-context';

const TOKEN_STORAGE_KEY = 'kivi_access_token';
const EMAIL_STORAGE_KEY = 'kivi_user_email';

function clearStoredSession(): void {
  localStorage.removeItem(TOKEN_STORAGE_KEY);
  localStorage.removeItem(EMAIL_STORAGE_KEY);
  setApiToken(null);
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const [token, setToken] = useState<string | null>(() => {
    const saved = localStorage.getItem(TOKEN_STORAGE_KEY);
    if (saved) {
      setApiToken(saved);
    }
    return saved;
  });
  const [user, setUser] = useState<AuthUser | null>(() => {
    const savedToken = localStorage.getItem(TOKEN_STORAGE_KEY);
    const savedEmail = localStorage.getItem(EMAIL_STORAGE_KEY);
    return savedToken && savedEmail ? { email: savedEmail } : null;
  });
  const [isBooting, setIsBooting] = useState<boolean>(() =>
    Boolean(localStorage.getItem(TOKEN_STORAGE_KEY)),
  );

  const logout = useCallback(() => {
    clearStoredSession();
    setToken(null);
    setUser(null);
  }, []);

  useEffect(() => {
    setUnauthorizedHandler(() => {
      logout();
    });
    return () => {
      setUnauthorizedHandler(null);
    };
  }, [logout]);

  // Verify any persisted JWT on boot against an authenticated endpoint
  useEffect(() => {
    let active = true;
    const savedToken = localStorage.getItem(TOKEN_STORAGE_KEY);
    if (!savedToken) {
      return;
    }

    setApiToken(savedToken);
    api.workspaces
      .list()
      .then(() => {
        if (!active) return;
        const savedEmail =
          localStorage.getItem(EMAIL_STORAGE_KEY) || 'Researcher';
        setToken(savedToken);
        setUser({ email: savedEmail });
      })
      .catch((err: unknown) => {
        if (!active) return;
        if (err instanceof ApiError && err.status === 401) {
          logout();
        }
      })
      .finally(() => {
        if (active) {
          setIsBooting(false);
        }
      });

    return () => {
      active = false;
    };
  }, [logout]);

  const login = useCallback(async (email: string, password: string) => {
    const normalizedEmail = email.trim().toLowerCase();
    const res = await api.auth.login(normalizedEmail, password);
    localStorage.setItem(TOKEN_STORAGE_KEY, res.access_token);
    localStorage.setItem(EMAIL_STORAGE_KEY, normalizedEmail);
    setApiToken(res.access_token);
    setToken(res.access_token);
    setUser({ email: normalizedEmail });
  }, []);

  const register = useCallback(
    async (email: string, password: string) => {
      const normalizedEmail = email.trim().toLowerCase();
      await api.auth.register(normalizedEmail, password);
      await login(normalizedEmail, password);
    },
    [login],
  );

  const value = useMemo<AuthContextValue>(
    () => ({
      token,
      user,
      isAuthenticated: Boolean(token),
      isBooting,
      login,
      register,
      logout,
    }),
    [token, user, isBooting, login, register, logout],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}
