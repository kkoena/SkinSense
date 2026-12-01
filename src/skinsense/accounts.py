"""User accounts: sign up, log in, and a saved profile (skin type, routine, ratings) per user.

Stored in a local SQLite file (data/users.db, never committed). Passwords are hashed with
PBKDF2-HMAC-SHA256 (200,000 iterations, random 16-byte salt); plain passwords are never stored.
A login creates a random session token (only its SHA-256 hash is stored) so a page refresh
keeps the user signed in for SESSION_DAYS.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import time
from pathlib import Path

from . import config as C

DB_PATH = C.ROOT / "data" / "users.db"
ITERATIONS = 200_000
SESSION_DAYS = 30
EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class AccountError(ValueError):
    """A message that is safe to show to the user."""


def _hash(password: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, ITERATIONS)


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class Accounts:
    def __init__(self, path: Path | str = DB_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY, email TEXT UNIQUE NOT NULL, name TEXT NOT NULL,
                    salt BLOB NOT NULL, pw_hash BLOB NOT NULL, profile TEXT NOT NULL DEFAULT '{}',
                    created REAL NOT NULL, last_login REAL);
                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL, expires REAL NOT NULL);
            """)

    def _db(self):
        return sqlite3.connect(self.path, timeout=10)

    # ------------------------------------------------------------ sign up / log in
    def sign_up(self, name: str, email: str, password: str, confirm: str | None = None) -> dict:
        name, email = (name or "").strip(), (email or "").strip().lower()
        if not name:
            raise AccountError("Please enter your name.")
        if not EMAIL.match(email):
            raise AccountError("Please enter a valid email address.")
        if len(password or "") < 8:
            raise AccountError("Use a password of at least 8 characters.")
        if confirm is not None and password != confirm:
            raise AccountError("The two passwords don't match.")
        salt = secrets.token_bytes(16)
        try:
            with self._db() as db:
                cur = db.execute("INSERT INTO users (email, name, salt, pw_hash, created) VALUES (?,?,?,?,?)",
                                 (email, name, salt, _hash(password, salt), time.time()))
                uid = cur.lastrowid
        except sqlite3.IntegrityError:
            raise AccountError("An account with this email already exists. Log in instead.") from None
        return {"id": uid, "email": email, "name": name}

    def log_in(self, email: str, password: str) -> dict:
        email = (email or "").strip().lower()
        with self._db() as db:
            row = db.execute("SELECT id, name, salt, pw_hash FROM users WHERE email=?", (email,)).fetchone()
            if not row or not hmac.compare_digest(_hash(password or "", row[2]), row[3]):
                raise AccountError("Email or password is incorrect.")
            db.execute("UPDATE users SET last_login=? WHERE id=?", (time.time(), row[0]))
        return {"id": row[0], "email": email, "name": row[1]}

    # ------------------------------------------------------------ sessions (stay signed in on refresh)
    def new_session(self, user_id: int) -> str:
        token = secrets.token_urlsafe(24)
        with self._db() as db:
            db.execute("DELETE FROM sessions WHERE expires < ?", (time.time(),))
            db.execute("INSERT INTO sessions VALUES (?,?,?)",
                       (_token_hash(token), user_id, time.time() + SESSION_DAYS * 86400))
        return token

    def user_for_session(self, token: str | None) -> dict | None:
        if not token:
            return None
        with self._db() as db:
            row = db.execute("""SELECT u.id, u.email, u.name FROM sessions s JOIN users u ON u.id = s.user_id
                                WHERE s.token_hash=? AND s.expires > ?""", (_token_hash(token), time.time())).fetchone()
        return {"id": row[0], "email": row[1], "name": row[2]} if row else None

    def end_session(self, token: str | None) -> None:
        if token:
            with self._db() as db:
                db.execute("DELETE FROM sessions WHERE token_hash=?", (_token_hash(token),))

    # ------------------------------------------------------------ saved profile
    def load_profile(self, user_id: int) -> dict:
        with self._db() as db:
            row = db.execute("SELECT profile FROM users WHERE id=?", (user_id,)).fetchone()
        try:
            return json.loads(row[0]) if row else {}
        except (TypeError, ValueError):
            return {}

    def save_profile(self, user_id: int, profile: dict) -> None:
        with self._db() as db:
            db.execute("UPDATE users SET profile=? WHERE id=?", (json.dumps(profile), user_id))
