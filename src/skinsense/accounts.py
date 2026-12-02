"""User accounts: sign up, log in, and a saved profile (skin type, routine, ratings) per user.

Stored in a local SQLite file (data/users.db, never committed). Passwords are hashed with
PBKDF2-HMAC-SHA256 (200,000 iterations, random 16-byte salt); plain passwords are never stored.
A login creates a random session token (only its SHA-256 hash is stored) so a page refresh
keeps the user signed in for SESSION_DAYS.

Admins: emails in ADMIN_EMAILS (plus any in the SKINSENSE_ADMINS environment variable, comma
separated) see the Admin portal. If SKINSENSE_ADMIN_PASSWORD is set (e.g. as a Streamlit Cloud
secret), the admin account is created with it on start-up, so it survives a server reset.
Demo users (is_demo = 1) are sample accounts for showing the portal; they get random passwords
nobody knows, so they cannot be logged into.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import random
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
ADMIN_EMAILS = {"koenadargan897@gmail.com"}
DEMO_DOMAIN = "demo.skinsense.app"


def admin_emails() -> set[str]:
    extra = {e.strip().lower() for e in os.environ.get("SKINSENSE_ADMINS", "").split(",") if e.strip()}
    return {e.lower() for e in ADMIN_EMAILS} | extra


def is_admin(user: dict | None) -> bool:
    return bool(user) and (user.get("email") or "").lower() in admin_emails()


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
            cols = {r[1] for r in db.execute("PRAGMA table_info(users)")}
            if "is_demo" not in cols:
                db.execute("ALTER TABLE users ADD COLUMN is_demo INTEGER NOT NULL DEFAULT 0")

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

    # ------------------------------------------------------------ admin portal
    def ensure_admin(self, name: str = "Koena", password: str | None = None) -> None:
        """Create the admin account from SKINSENSE_ADMIN_PASSWORD if it does not exist yet."""
        password = password or os.environ.get("SKINSENSE_ADMIN_PASSWORD")
        if not password:
            return
        for email in sorted(ADMIN_EMAILS):
            try:
                self.sign_up(name, email, password)
            except AccountError:
                pass                                   # already exists (or password too short)

    def list_users(self) -> list[dict]:
        with self._db() as db:
            rows = db.execute("SELECT id, email, name, profile, created, last_login, is_demo FROM users "
                              "ORDER BY created DESC").fetchall()
        out = []
        for uid, email, name, prof, created, last, demo in rows:
            try:
                prof = json.loads(prof or "{}")
            except ValueError:
                prof = {}
            out.append({"id": uid, "email": email, "name": name, "profile": prof, "created": created,
                        "last_login": last, "is_demo": bool(demo), "is_admin": email in admin_emails()})
        return out

    def delete_user(self, user_id: int) -> None:
        with self._db() as db:
            row = db.execute("SELECT email FROM users WHERE id=?", (user_id,)).fetchone()
            if row and row[0] in admin_emails():
                raise AccountError("Admin accounts can't be deleted here.")
            db.execute("DELETE FROM sessions WHERE user_id=?", (user_id,))
            db.execute("DELETE FROM users WHERE id=?", (user_id,))

    def delete_demo_users(self) -> int:
        with self._db() as db:
            ids = [r[0] for r in db.execute("SELECT id FROM users WHERE is_demo=1")]
            db.executemany("DELETE FROM sessions WHERE user_id=?", [(i,) for i in ids])
            db.execute("DELETE FROM users WHERE is_demo=1")
        return len(ids)

    def seed_demo_users(self, product_ids: list[str], n: int = 21, seed: int = 7) -> int:
        """Add n sample accounts with realistic skin profiles, routines and ratings (skipped if present)."""
        with self._db() as db:
            if db.execute("SELECT COUNT(*) FROM users WHERE is_demo=1").fetchone()[0]:
                return 0
        rng = random.Random(seed)
        pids = list(product_ids)
        now = time.time()
        kinds = ["worked"] * 5 + ["neutral"] * 2 + ["didnt_meet"] * 2 + ["discomfort"]
        skin = ["combination"] * 8 + ["oily"] * 6 + ["dry"] * 4 + ["normal"] * 3
        rng.shuffle(skin)
        made = 0
        for i, name in enumerate(DEMO_NAMES[:n]):
            email = f"{name.split()[0].lower()}.{name.split()[-1].lower()}@{DEMO_DOMAIN}"
            salt = secrets.token_bytes(16)
            pw = secrets.token_urlsafe(18)                 # random: demo accounts can't be logged into
            profile = {"skin_type": skin[i % len(skin)], "sensitive": rng.random() < 0.35,
                       "budget": rng.choice([500, 800, 1000, 1500, 2000, 3000]),
                       "routine": rng.sample(pids, k=min(len(pids), rng.randint(0, 5))) if pids else [],
                       "feedback": [[p, rng.choice(kinds)] for p in
                                    (rng.sample(pids, k=min(len(pids), rng.randint(0, 8))) if pids else [])]}
            created = now - rng.uniform(1, 45) * 86400
            last = min(now, created + rng.uniform(0, 30) * 86400) if rng.random() < 0.85 else None
            try:
                with self._db() as db:
                    db.execute("INSERT INTO users (email, name, salt, pw_hash, profile, created, last_login, is_demo) "
                               "VALUES (?,?,?,?,?,?,?,1)", (email, name, salt, _hash(pw, salt),
                                                            json.dumps(profile), created, last))
                made += 1
            except sqlite3.IntegrityError:
                pass
        return made


DEMO_NAMES = ["Aanya Mehta", "Riya Kapoor", "Ishita Verma", "Kavya Nair", "Saanvi Gupta", "Diya Malhotra",
              "Meera Iyer", "Tanvi Joshi", "Ananya Reddy", "Nisha Bansal", "Pooja Sethi", "Sneha Kulkarni",
              "Arjun Singh", "Rohan Desai", "Kabir Chopra", "Aditya Rao", "Vihaan Arora", "Ishaan Bhatia",
              "Simran Kaur", "Zara Khan", "Neha Agarwal", "Kriti Sinha", "Tara Menon", "Dev Saxena"]
