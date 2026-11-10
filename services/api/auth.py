"""Researcher passwords (scrypt) and signed bearer tokens (HMAC-SHA256), standard library only.

A token is "<email>|<expiry>|<signature>" in URL-safe base64. The signing secret comes from
EAVA_SECRET in .env, or a random secret kept in data/.eava_secret.
"""

import base64
import hashlib
import hmac
import os
import secrets
import time
from pathlib import Path

TOKEN_HOURS = 12


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
    return f"scrypt${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, salt, digest = stored.split("$")
    except ValueError:
        return False
    candidate = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=2**14, r=8, p=1)
    return hmac.compare_digest(candidate.hex(), digest)


def load_secret(fallback_file: Path = Path("data/.eava_secret")) -> bytes:
    if os.environ.get("EAVA_SECRET"):
        return os.environ["EAVA_SECRET"].encode()
    if not fallback_file.exists():
        fallback_file.parent.mkdir(parents=True, exist_ok=True)
        fallback_file.write_text(secrets.token_hex(32), encoding="utf-8")
    return fallback_file.read_text(encoding="utf-8").strip().encode()


def issue_token(email: str, secret: bytes, hours: int = TOKEN_HOURS) -> str:
    payload = f"{email}|{int(time.time()) + hours * 3600}"
    signature = hmac.new(secret, payload.encode(), hashlib.sha256).hexdigest()
    return base64.urlsafe_b64encode(f"{payload}|{signature}".encode()).decode()


def read_token(token: str, secret: bytes) -> str | None:
    """Return the email in a valid, unexpired token, else None."""
    try:
        email, expiry, signature = base64.urlsafe_b64decode(token).decode().split("|")
    except (ValueError, UnicodeDecodeError):
        return None
    expected = hmac.new(secret, f"{email}|{expiry}".encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, signature) or int(expiry) < time.time():
        return None
    return email
