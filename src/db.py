"""SQLite persistence for users, sessions, and screenshot scan history."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "phishvision.db"
UPLOADS_DIR = ROOT / "data" / "uploads"
SESSION_TTL_HOURS = 24 * 7


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%S UTC")


def hash_password(password: str, salt_hex: Optional[str] = None) -> str:
    """Hash a password using PBKDF2-HMAC-SHA256 with a random 16-byte salt."""
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return f"{salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored salt$hash string."""
    try:
        salt_hex, expected_hex = stored_hash.split("$", 1)
    except ValueError:
        return False
    candidate = hash_password(password, salt_hex=salt_hex).split("$", 1)[1]
    return hmac.compare_digest(candidate, expected_hex)


class Database:
    """Lightweight SQLite wrapper managing users, sessions, and scan entries."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._seed_default_admin()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    email TEXT NOT NULL DEFAULT '',
                    role TEXT NOT NULL DEFAULT 'analyst' CHECK (role IN ('admin', 'analyst')),
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS scan_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    scan_type TEXT NOT NULL DEFAULT 'screenshot',
                    source_type TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    target_url TEXT NOT NULL DEFAULT '',
                    saved_image_path TEXT NOT NULL DEFAULT '',
                    model_mode TEXT NOT NULL,
                    primary_prediction TEXT NOT NULL,
                    primary_confidence REAL NOT NULL,
                    phishing_probability REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    actual_label TEXT,
                    notes TEXT NOT NULL DEFAULT '',
                    results_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            # Safe migration for existing databases created before scan_type/target_url
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(scan_history)").fetchall()}
            if "scan_type" not in cols:
                conn.execute("ALTER TABLE scan_history ADD COLUMN scan_type TEXT NOT NULL DEFAULT 'screenshot'")
            if "target_url" not in cols:
                conn.execute("ALTER TABLE scan_history ADD COLUMN target_url TEXT NOT NULL DEFAULT ''")

    def _seed_default_admin(self) -> None:
        with self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            if count == 0:
                conn.execute(
                    """
                    INSERT INTO users (username, email, role, password_hash, created_at)
                    VALUES (?, ?, 'admin', ?, ?)
                    """,
                    ("admin", "admin@phishvision.local", hash_password("admin123"), _iso(_utc_now())),
                )

    # ---------- Users & Auth ----------

    def create_user(
        self,
        username: str,
        password: str,
        email: str = "",
        role: str = "analyst",
    ) -> dict:
        clean_user = username.strip()
        if len(clean_user) < 3 or len(clean_user) > 32:
            raise ValueError("Username must be between 3 and 32 characters.")
        if len(password) < 4:
            raise ValueError("Password must be at least 4 characters.")
        if role not in ("admin", "analyst"):
            raise ValueError("Role must be 'admin' or 'analyst'.")

        now_str = _iso(_utc_now())
        pw_hash = hash_password(password)
        with self._connect() as conn:
            try:
                cur = conn.execute(
                    """
                    INSERT INTO users (username, email, role, password_hash, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (clean_user, email.strip(), role, pw_hash, now_str),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"Username '{clean_user}' already exists.") from exc
            user_id = int(cur.lastrowid)
        return self.get_user_by_id(user_id)  # type: ignore[return-value]

    def authenticate(self, username: str, password: str) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, username, email, role, password_hash, created_at FROM users WHERE username = ?",
                (username.strip(),),
            ).fetchone()
        if row is None or not verify_password(password, row["password_hash"]):
            return None
        return {
            "id": row["id"],
            "username": row["username"],
            "email": row["email"],
            "role": row["role"],
            "created_at": row["created_at"],
        }

    def get_user_by_id(self, user_id: int) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, username, email, role, created_at FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
        return dict(row) if row else None

    def create_session(self, user_id: int) -> str:
        token = secrets.token_urlsafe(32)
        now = _utc_now()
        exp = now + timedelta(hours=SESSION_TTL_HOURS)
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO sessions (token, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                (token, user_id, _iso(now), _iso(exp)),
            )
        return token

    def get_user_by_session(self, token: str) -> Optional[dict]:
        if not token:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT u.id, u.username, u.email, u.role, u.created_at, s.expires_at
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token = ?
                """,
                (token,),
            ).fetchone()
            if row is None:
                return None
            exp_dt = datetime.strptime(row["expires_at"], "%Y-%m-%d %H:%M:%S UTC").replace(
                tzinfo=timezone.utc
            )
            if exp_dt < _utc_now():
                conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
                return None
        return {
            "id": row["id"],
            "username": row["username"],
            "email": row["email"],
            "role": row["role"],
            "created_at": row["created_at"],
        }

    def delete_session(self, token: str) -> None:
        if not token:
            return
        with self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE token = ?", (token,))

    def list_users_with_stats(self) -> List[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    u.id,
                    u.username,
                    u.email,
                    u.role,
                    u.created_at,
                    COUNT(s.id) AS total_scans,
                    COALESCE(SUM(CASE WHEN s.primary_prediction = 'phishing' THEN 1 ELSE 0 END), 0) AS phishing_count
                FROM users u
                LEFT JOIN scan_history s ON s.user_id = u.id
                GROUP BY u.id
                ORDER BY u.id ASC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def update_user_role(self, target_user_id: int, new_role: str) -> Optional[dict]:
        if new_role not in ("admin", "analyst"):
            raise ValueError("Role must be 'admin' or 'analyst'.")
        with self._connect() as conn:
            conn.execute("UPDATE users SET role = ? WHERE id = ?", (new_role, target_user_id))
        return self.get_user_by_id(target_user_id)

    def delete_user(self, target_user_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM users WHERE id = ?", (target_user_id,))
            return cur.rowcount > 0

    # ---------- Scan History ----------

    def record_scan(
        self,
        user_id: int,
        source_type: str,
        filename: str,
        saved_image_path: str,
        model_mode: str,
        results: List[dict],
        actual_label: Optional[str] = None,
        notes: str = "",
        scan_type: str = "screenshot",
        target_url: str = "",
    ) -> dict:
        """Persist a screenshot or URL scan entry and return its stored representation."""
        # Prefer mobilenet_v2 as primary summary when running 'all'
        primary = next((r for r in results if r["model"] == "mobilenet_v2"), results[0])
        now_str = _iso(_utc_now())

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO scan_history (
                    user_id, scan_type, source_type, filename, target_url, saved_image_path,
                    model_mode, primary_prediction, primary_confidence,
                    phishing_probability, latency_ms, actual_label,
                    notes, results_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    scan_type,
                    source_type,
                    filename,
                    target_url,
                    saved_image_path,
                    model_mode,
                    primary["prediction"],
                    float(primary["confidence"]),
                    float(primary["phishing_probability"]),
                    float(primary["latency_ms"]),
                    actual_label,
                    notes.strip(),
                    json.dumps(results),
                    now_str,
                ),
            )
            scan_id = int(cur.lastrowid)
        return self.get_scan(scan_id)  # type: ignore[return-value]

    def _format_scan_row(self, row: sqlite3.Row) -> dict:
        d = dict(row)
        d["results"] = json.loads(d.pop("results_json"))
        d["image_url"] = f"/api/scan-image/{d['id']}" if d.get("saved_image_path") else None
        return d

    def get_scan(self, scan_id: int) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT s.*, u.username
                FROM scan_history s
                JOIN users u ON u.id = s.user_id
                WHERE s.id = ?
                """,
                (scan_id,),
            ).fetchone()
        return self._format_scan_row(row) if row else None

    def list_scans(
        self,
        viewer_user_id: int,
        viewer_role: str,
        scope: str = "mine",
        prediction_filter: str = "all",
        scan_type_filter: str = "all",
        query: str = "",
        filter_user_id: Optional[int] = None,
        limit: int = 100,
    ) -> List[dict]:
        """List scans scoped to current user (or all users for admins)."""
        clauses = []
        params: List[Any] = []

        if viewer_role != "admin" or scope != "all":
            clauses.append("s.user_id = ?")
            params.append(viewer_user_id)
        elif filter_user_id is not None:
            clauses.append("s.user_id = ?")
            params.append(filter_user_id)

        if prediction_filter in ("phishing", "legitimate"):
            clauses.append("s.primary_prediction = ?")
            params.append(prediction_filter)

        if scan_type_filter in ("screenshot", "url"):
            clauses.append("s.scan_type = ?")
            params.append(scan_type_filter)

        if query.strip():
            like = f"%{query.strip()}%"
            clauses.append("(s.filename LIKE ? OR s.target_url LIKE ? OR s.notes LIKE ? OR u.username LIKE ?)")
            params.extend([like, like, like, like])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT s.*, u.username
            FROM scan_history s
            JOIN users u ON u.id = s.user_id
            {where_sql}
            ORDER BY s.id DESC
            LIMIT ?
        """
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._format_scan_row(r) for r in rows]

    def delete_scan(self, scan_id: int, viewer_user_id: int, viewer_role: str) -> Optional[str]:
        """Delete a scan if owned by user or viewer is admin; returns saved_image_path if deleted."""
        scan = self.get_scan(scan_id)
        if scan is None:
            return None
        if viewer_role != "admin" and scan["user_id"] != viewer_user_id:
            raise PermissionError("You do not have permission to delete this scan.")
        with self._connect() as conn:
            conn.execute("DELETE FROM scan_history WHERE id = ?", (scan_id,))
        return scan["saved_image_path"]
