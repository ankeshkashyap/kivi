"""Tests for email/password authentication."""

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from fastapi import Depends, status
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool
from sqlalchemy.orm import sessionmaker

from config import settings
from database import Base, get_db
from main import app
from models import User
from auth import (
    create_access_token,
    decode_access_token,
    get_current_user,
    hash_password,
    verify_password,
)

# Use a file-based SQLite database with StaticPool so all connections share the same DB.
SQLALCHEMY_DATABASE_URL = "sqlite:////tmp/kivi_ws_test.db"
engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base.metadata.create_all(bind=engine)


def override_get_db():
    try:
        db = TestingSessionLocal()
        yield db
    finally:
        db.close()


app.dependency_overrides[get_db] = override_get_db

client = TestClient(app)


@pytest.fixture(autouse=True)
def clear_db():
    """Ensure each test starts with empty tables."""
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_register_success():
    payload = {"email": "alice@example.com", "password": "SecurePass123!"}
    resp = client.post("/auth/register", json=payload)
    assert resp.status_code == status.HTTP_201_CREATED
    data = resp.json()
    assert data["email"] == "alice@example.com"
    assert data["id"] is not None
    assert data["is_active"] is True
    # Password hash must never be returned.
    assert "password_hash" not in data
    assert "google_id" not in data


def test_register_duplicate_email():
    payload = {"email": "bob@example.com", "password": "Pass123!"}
    client.post("/auth/register", json=payload)
    dup_resp = client.post("/auth/register", json=payload)
    assert dup_resp.status_code == status.HTTP_409_CONFLICT
    assert "already registered" in dup_resp.json()["detail"]


def test_login_success():
    # Register first.
    reg = client.post(
        "/auth/register",
        json={"email": "charlie@example.com", "password": "Pass456!"},
    )
    assert reg.status_code == status.HTTP_201_CREATED

    # Login with correct credentials.
    login_resp = client.post(
        "/auth/login",
        json={"email": "charlie@example.com", "password": "Pass456!"},
    )
    assert login_resp.status_code == status.HTTP_200_OK
    data = login_resp.json()
    assert data["token_type"] == "bearer"
    assert "access_token" in data
    assert data["expires_in"] == settings.access_token_expires_minutes * 60


def test_login_invalid_password():
    # Register first.
    client.post("/auth/register", json={"email": "dave@example.com", "password": "Pass789!"})

    # Login with wrong password.
    resp = client.post(
        "/auth/login",
        json={"email": "dave@example.com", "password": "wrongpass"},
    )
    assert resp.status_code == status.HTTP_401_UNAUTHORIZED
    assert resp.json()["detail"] == "Invalid email or password"


def test_login_unknown_email():
    # Try to login with an email that doesn't exist.
    resp = client.post(
        "/auth/login",
        json={"email": "unknown@example.com", "password": "anypassword"},
    )
    assert resp.status_code == status.HTTP_401_UNAUTHORIZED
    assert resp.json()["detail"] == "Invalid email or password"


def test_protected_route_without_token():
    resp = client.get("/health")
    assert resp.status_code == status.HTTP_200_OK  # health is public

    # Try a protected endpoint (none yet) — we'll add a tiny one for testing.


# ---------------------------------------------------------------------------
# Minimal protected route for testing the dependency
# ---------------------------------------------------------------------------


@app.get("/auth/me", response_model=dict)
def read_me(user: User = Depends(get_current_user)):
    """Tiny protected endpoint to test get_current_user."""
    return {"id": user.id, "email": user.email}


# Override again to include the new endpoint.
app.dependency_overrides[get_db] = override_get_db


def test_protected_route_missing_token():
    resp = client.get("/auth/me")
    assert resp.status_code == status.HTTP_401_UNAUTHORIZED
    assert "Not authenticated" in resp.json()["detail"]


def test_protected_route_invalid_token():
    resp = client.get("/auth/me", headers={"Authorization": "Bearer invalid.token.here"})
    assert resp.status_code == status.HTTP_401_UNAUTHORIZED
    assert "Invalid or expired token" in resp.json()["detail"]


def test_protected_route_expired_token():
    # Create a user.
    reg = client.post(
        "/auth/register",
        json={"email": "expired@example.com", "password": "Pass123!"},
    )
    user_id = reg.json()["id"]

    # Manually craft an expired token.
    expired_payload = {
        "sub": str(user_id),
        "iat": datetime.now(timezone.utc),
        "exp": datetime.now(timezone.utc) - timedelta(minutes=5),
        "type": "access",
    }
    import jwt

    token = jwt.encode(
        expired_payload,
        settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
    )

    resp = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == status.HTTP_401_UNAUTHORIZED
    assert "Invalid or expired token" in resp.json()["detail"]


def test_protected_route_valid_token():
    # Register first, then login to get a valid token.
    client.post(
        "/auth/register",
        json={"email": "valid@example.com", "password": "Pass123!"},
    )
    login_resp = client.post(
        "/auth/login",
        json={"email": "valid@example.com", "password": "Pass123!"},
    )
    token = login_resp.json()["access_token"]

    me_resp = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me_resp.status_code == status.HTTP_200_OK
    data = me_resp.json()
    assert data["email"] == "valid@example.com"
    assert data["id"] is not None


# ---------------------------------------------------------------------------
# Password hashing tests
# ---------------------------------------------------------------------------


def test_hash_password_different_hashes():
    plain = "Password123!"
    h1 = hash_password(plain)
    h2 = hash_password(plain)
    assert h1 != h2  # bcrypt salts are unique per hash.
    assert verify_password(plain, h1) is True
    assert verify_password(plain, h2) is True


def test_verify_password_wrong():
    h = hash_password("correct")
    assert verify_password("wrong", h) is False


def test_verify_password_empty_hash():
    assert verify_password("anything", "") is False


def test_verify_password_google_user():
    # Google-only users have no local password.
    user = User(email="google@example.com", password_hash=None, google_id="g123", is_active=True)
    assert verify_password("anything", user.password_hash) is False


# ---------------------------------------------------------------------------
# JWT decoding tests
# ---------------------------------------------------------------------------


def test_decode_access_token_valid():
    user_id = uuid.uuid4()
    token = create_access_token(user_id)
    decoded = decode_access_token(token)
    assert decoded == user_id


def test_decode_access_token_malformed():
    assert decode_access_token("not.a.token") is None


def test_decode_access_token_expired():
    user_id = uuid.uuid4()
    expired_payload = {
        "sub": str(user_id),
        "iat": datetime.now(timezone.utc),
        "exp": datetime.now(timezone.utc) - timedelta(minutes=5),
        "type": "access",
    }
    import jwt

    token = jwt.encode(
        expired_payload,
        settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
    )
    assert decode_access_token(token) is None


def test_decode_access_token_wrong_type():
    user_id = uuid.uuid4()
    payload = {
        "sub": str(user_id),
        "iat": datetime.now(timezone.utc),
        "exp": datetime.now(timezone.utc) + timedelta(minutes=30),
        "type": "refresh",
    }
    import jwt

    token = jwt.encode(
        payload,
        settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
    )
    assert decode_access_token(token) is None


