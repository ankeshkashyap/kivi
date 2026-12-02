"""Password hashing, JWT helpers, auth dependency, and auth routes."""

from __future__ import annotations

import secrets
from urllib.parse import urlencode

import httpx
from fastapi import APIRouter, Cookie, Depends, HTTPException, Response, status
from fastapi.responses import RedirectResponse

import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional

import bcrypt
import jwt
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from config import settings
from database import get_db
from models import User
from schemas import TokenResponse, UserCreate, UserLogin, UserResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/auth", tags=["auth"])
bearer_scheme = HTTPBearer(auto_error=False)

# ---------------------------------------------------------------------------
# Password hashing
# ---------------------------------------------------------------------------


def hash_password(plaintext: str) -> str:
    """Hash a plaintext password with bcrypt and return the hash string.

    bcrypt is a slow, adaptive, salted hashing algorithm designed for
    passwords. The returned string is the bcrypt hash (never the plaintext).
    """
    salt = bcrypt.gensalt()
    hashed = bcrypt.hashpw(plaintext.encode("utf-8"), salt)
    return hashed.decode("utf-8")


def verify_password(plaintext: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash.

    Uses a constant-time comparison via bcrypt.checkpw. Returns False for
    users without a local password (Google-only accounts).
    """
    if not password_hash:
        return False
    try:
        return bcrypt.checkpw(plaintext.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:
        # Malformed hash (e.g. not a valid bcrypt string).
        return False


# ---------------------------------------------------------------------------
# JWT helpers
# ---------------------------------------------------------------------------


def create_access_token(user_id: uuid.UUID) -> str:
    """Create a signed HS256 JWT containing the user identity."""
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(user_id),
        "iat": now,
        "exp": now + timedelta(minutes=settings.access_token_expires_minutes),
        "type": "access",
    }
    token = jwt.encode(payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)
    return token


def decode_access_token(token: str) -> Optional[uuid.UUID]:
    """Validate a JWT and return the user id, or None if invalid/expired."""
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret_key,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["exp", "iat", "sub"]},
        )
    except jwt.PyJWTError:
        return None

    # Reject tokens of other types (e.g. refresh tokens) defensively.
    if payload.get("type") != "access":
        return None

    try:
        return uuid.UUID(payload["sub"])
    except (KeyError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Authenticated user dependency
# ---------------------------------------------------------------------------


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    """Resolve the authenticated user from a bearer token.

    Returns 401 for missing, malformed, expired, or unknown tokens.
    """
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_id = decode_access_token(credentials.credentials)
    if user_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user = db.execute(select(User).where(User.id == user_id)).scalar_one_or_none()
    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return user


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post("/register", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
def register(payload: UserCreate, db: Session = Depends(get_db)) -> User:
    """Register a new email/password account.

    Enforces unique email identity and hashes the password before persistence.
    """
    email = payload.email.strip().lower()

    existing = db.execute(select(User).where(User.email == email)).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Email already registered",
        )

    user = User(
        email=email,
        password_hash=hash_password(payload.password),
        google_id=None,
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


@router.post("/login", response_model=TokenResponse)
def login(payload: UserLogin, db: Session = Depends(get_db)) -> dict:
    """Authenticate with email and password.

    Returns a signed JWT access token on success. Returns the same 401
    response for an unknown email or a wrong password so callers cannot
    enumerate registered accounts.
    """
    email = payload.email.strip().lower()
    user = db.execute(select(User).where(User.email == email)).scalar_one_or_none()

    # Same error message whether the email is unknown or the password is wrong.
    if user is None or not verify_password(payload.password, user.password_hash): # type: ignore
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = create_access_token(user.id)
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in": settings.access_token_expires_minutes * 60,
    }

    # ---------------------------------------------------------------------------
# Google OAuth 2.0
# ---------------------------------------------------------------------------

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"
OAUTH_STATE_COOKIE = "kivi_oauth_state"


def _exchange_google_code_for_userinfo(code: str) -> dict:
    """Exchange a Google authorization code for the user's verified profile."""
    with httpx.Client(timeout=10.0) as client:
        token_resp = client.post(
            GOOGLE_TOKEN_URL,
            data={
                "code": code,
                "client_id": settings.google_client_id,
                "client_secret": settings.google_client_secret,
                "redirect_uri": settings.google_redirect_uri,
                "grant_type": "authorization_code",
            },
        )
        if token_resp.status_code != 200:
            logger.warning("Google token exchange failed: %s", token_resp.status_code)
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Failed to authenticate with Google",
            )

        google_access_token = token_resp.json().get("access_token")
        if not google_access_token:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Failed to authenticate with Google",
            )

        userinfo_resp = client.get(
            GOOGLE_USERINFO_URL,
            headers={"Authorization": f"Bearer {google_access_token}"},
        )
        if userinfo_resp.status_code != 200:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Failed to fetch Google user profile",
            )

        return userinfo_resp.json()


def _frontend_error_redirect(detail: str) -> RedirectResponse:
    """Redirect back to the frontend Landing/Auth page with an error query param."""
    base = settings.frontend_url.rstrip("/")
    query = urlencode({"error": detail})
    redirect_resp = RedirectResponse(
        url=f"{base}/?{query}",
        status_code=status.HTTP_302_FOUND,
    )
    redirect_resp.delete_cookie(key=OAUTH_STATE_COOKIE)
    return redirect_resp


@router.get("/google/login")
def google_login() -> RedirectResponse:
    """Redirect the user to Google's OAuth 2.0 consent screen."""
    if not settings.google_client_id or not settings.google_client_secret:
        return _frontend_error_redirect("Google OAuth is not configured")

    state = secrets.token_urlsafe(32)
    params = urlencode(
        {
            "client_id": settings.google_client_id,
            "redirect_uri": settings.google_redirect_uri,
            "response_type": "code",
            "scope": "openid email profile",
            "state": state,
            "access_type": "online",
            "prompt": "select_account",
        }
    )

    response = RedirectResponse(url=f"{GOOGLE_AUTH_URL}?{params}", status_code=status.HTTP_302_FOUND)
    response.set_cookie(
        key=OAUTH_STATE_COOKIE,
        value=state,
        max_age=600,
        httponly=True,
        samesite="lax",
        secure=settings.google_redirect_uri.startswith("https://"),
    )
    return response


@router.get("/google/callback")
def google_callback(
    code: Optional[str] = None,
    state: Optional[str] = None,
    error: Optional[str] = None,
    oauth_state: Optional[str] = Cookie(default=None, alias=OAUTH_STATE_COOKIE),
    db: Session = Depends(get_db),
) -> RedirectResponse:
    """Validate Google's OAuth callback, link/create the user, and redirect with Kivi JWT."""
    if error:
        return _frontend_error_redirect(f"Google OAuth error: {error}")

    if not code or not state or not oauth_state or not secrets.compare_digest(state, oauth_state):
        return _frontend_error_redirect("Invalid or missing OAuth state")

    try:
        userinfo = _exchange_google_code_for_userinfo(code)
    except HTTPException as exc:
        return _frontend_error_redirect(str(exc.detail))

    google_id = userinfo.get("sub")
    raw_email = userinfo.get("email")
    email_verified = userinfo.get("email_verified")

    if not google_id or not raw_email or email_verified is not True:
        return _frontend_error_redirect("Google account must have a verified email")

    email = raw_email.strip().lower()

    # 1. Existing Google-linked user
    user = db.execute(select(User).where(User.google_id == google_id)).scalar_one_or_none()

    # 2. Existing email/password user -> link Google ID safely (email is verified)
    if user is None:
        user = db.execute(select(User).where(User.email == email)).scalar_one_or_none()
        if user is not None:
            user.google_id = google_id
            db.commit()
            db.refresh(user)

    # 3. Brand new Google-only user (password_hash stays None)
    if user is None:
        user = User(
            email=email,
            password_hash=None,
            google_id=google_id,
            is_active=True,
        )
        db.add(user)
        db.commit()
        db.refresh(user)

    if not user.is_active:
        return _frontend_error_redirect("Account is inactive")

    token = create_access_token(user.id)
    fragment = urlencode(
        {
            "access_token": token,
            "token_type": "bearer",
            "email": user.email,
        }
    )
    base = settings.frontend_url.rstrip("/")
    redirect_resp = RedirectResponse(
        url=f"{base}/#{fragment}",
        status_code=status.HTTP_302_FOUND,
    )
    redirect_resp.delete_cookie(key=OAUTH_STATE_COOKIE)
    return redirect_resp