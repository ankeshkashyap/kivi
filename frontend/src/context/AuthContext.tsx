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

const OAUTH_SENSITIVE_KEYS = [
  'access_token',
  'token',
  'token_type',
  'expires_in',
  'code',
  'state',
  'email',
  'error',
];

interface ParsedOAuthUrl {
  token: string | null;
  email: string | null;
  error: string | null;
  hasAuthParams: boolean;
}

function readOAuthCallbackFromUrl(): ParsedOAuthUrl {
  if (typeof window === 'undefined') {
    return { token: null, email: null, error: null, hasAuthParams: false };
  }

  const queryParams = new URLSearchParams(window.location.search);
  const rawHash = window.location.hash.startsWith('#')
    ? window.location.hash.slice(1)
    : window.location.hash;
  const hashParams = new URLSearchParams(rawHash);

  const token =
    hashParams.get('access_token') ||
    hashParams.get('token') ||
    queryParams.get('access_token') ||
    queryParams.get('token');
  const email = hashParams.get('email') || queryParams.get('email');
  const error = queryParams.get('error') || hashParams.get('error');

  const hasAuthParams = OAUTH_SENSITIVE_KEYS.some(
    (key) => queryParams.has(key) || hashParams.has(key),
  );

  return {
    token: token?.trim() || null,
    email: email?.trim().toLowerCase() || null,
    error: error?.trim() || null,
    hasAuthParams,
  };
}

function scrubOAuthUrlParams(): void {
  if (typeof window === 'undefined') return;

  const queryParams = new URLSearchParams(window.location.search);
  const rawHash = window.location.hash.startsWith('#')
    ? window.location.hash.slice(1)
    : window.location.hash;
  const hashParams = new URLSearchParams(rawHash);

  let queryModified = false;
  let hashIsAuthFragment = false;

  for (const key of OAUTH_SENSITIVE_KEYS) {
    if (queryParams.has(key)) {
      queryParams.delete(key);
      queryModified = true;
    }
    if (hashParams.has(key)) {
      hashIsAuthFragment = true;
    }
  }

  if (!queryModified && !hashIsAuthFragment) {
    return;
  }

  const nextSearch = queryParams.toString();
  const nextHash = hashIsAuthFragment ? '' : window.location.hash;
  const nextUrl = `${window.location.pathname}${nextSearch ? `?${nextSearch}` : ''}${nextHash}`;
  window.history.replaceState(null, '', nextUrl);
}

function clearStoredSession(): void {
  localStorage.removeItem(TOKEN_STORAGE_KEY);
  localStorage.removeItem(EMAIL_STORAGE_KEY);
  setApiToken(null);
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const [initialOAuth] = useState<ParsedOAuthUrl>(() =>
    readOAuthCallbackFromUrl(),
  );

  const [token, setToken] = useState<string | null>(() => {
    const resolved =
      initialOAuth.token ?? localStorage.getItem(TOKEN_STORAGE_KEY);
    if (resolved) {
      setApiToken(resolved);
    }
    return resolved;
  });

  const [user, setUser] = useState<AuthUser | null>(() => {
    if (initialOAuth.token) {
      return { email: initialOAuth.email || 'Researcher' };
    }
    const savedToken = localStorage.getItem(TOKEN_STORAGE_KEY);
    const savedEmail = localStorage.getItem(EMAIL_STORAGE_KEY);
    return savedToken && savedEmail ? { email: savedEmail } : null;
  });

  const [oauthError, setOAuthError] = useState<string | null>(
    () => initialOAuth.error,
  );

  const [isBooting, setIsBooting] = useState<boolean>(() =>
    Boolean(initialOAuth.token ?? localStorage.getItem(TOKEN_STORAGE_KEY)),
  );

  const logout = useCallback(() => {
    clearStoredSession();
    setToken(null);
    setUser(null);
  }, []);

  const clearOAuthError = useCallback(() => {
    setOAuthError(null);
  }, []);

  useEffect(() => {
    setUnauthorizedHandler(() => {
      logout();
    });
    return () => {
      setUnauthorizedHandler(null);
    };
  }, [logout]);

  // Persist OAuth callback token, scrub URL params immediately, and verify JWT
  useEffect(() => {
    if (initialOAuth.hasAuthParams) {
      if (initialOAuth.token) {
        localStorage.setItem(TOKEN_STORAGE_KEY, initialOAuth.token);
        if (initialOAuth.email) {
          localStorage.setItem(EMAIL_STORAGE_KEY, initialOAuth.email);
        }
        setApiToken(initialOAuth.token);
      }
      scrubOAuthUrlParams();
    }

    const activeToken =
      initialOAuth.token ?? localStorage.getItem(TOKEN_STORAGE_KEY);
    if (!activeToken) {
      return;
    }

    let active = true;
    setApiToken(activeToken);
    api.workspaces
      .list()
      .then(() => {
        if (!active) return;
        const resolvedEmail =
          initialOAuth.email ||
          localStorage.getItem(EMAIL_STORAGE_KEY) ||
          'Researcher';
        localStorage.setItem(EMAIL_STORAGE_KEY, resolvedEmail);
        setToken(activeToken);
        setUser({ email: resolvedEmail });
      })
      .catch((err: unknown) => {
        if (!active) return;
        if (err instanceof ApiError && err.status === 401) {
          logout();
          if (initialOAuth.token) {
            setOAuthError('Google sign-in token was rejected or expired.');
          }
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
  }, [initialOAuth, logout]);

  const login = useCallback(async (email: string, password: string) => {
    const normalizedEmail = email.trim().toLowerCase();
    const res = await api.auth.login(normalizedEmail, password);
    localStorage.setItem(TOKEN_STORAGE_KEY, res.access_token);
    localStorage.setItem(EMAIL_STORAGE_KEY, normalizedEmail);
    setApiToken(res.access_token);
    setToken(res.access_token);
    setUser({ email: normalizedEmail });
    setOAuthError(null);
  }, []);

  const register = useCallback(
    async (email: string, password: string) => {
      const normalizedEmail = email.trim().toLowerCase();
      await api.auth.register(normalizedEmail, password);
      await login(normalizedEmail, password);
    },
    [login],
  );

  const loginWithGoogle = useCallback(() => {
    setOAuthError(null);
    window.location.assign(api.auth.googleLoginUrl());
  }, []);

  const value = useMemo<AuthContextValue>(
    () => ({
      token,
      user,
      isAuthenticated: Boolean(token),
      isBooting,
      oauthError,
      clearOAuthError,
      login,
      register,
      loginWithGoogle,
      logout,
    }),
    [
      token,
      user,
      isBooting,
      oauthError,
      clearOAuthError,
      login,
      register,
      loginWithGoogle,
      logout,
    ],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}
