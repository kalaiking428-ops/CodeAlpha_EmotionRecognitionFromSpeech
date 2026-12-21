"""SQLite persistence layer for users, prediction logs, and admin audit trail."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from src.config import PROJECT_ROOT

WEB_DATA_DIR = PROJECT_ROOT / "web_data"
DB_PATH = WEB_DATA_DIR / "ser_platform.db"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def hash_password(password: str, salt: str | None = None) -> str:
    """Hash password with PBKDF2-HMAC-SHA256 and per-user random salt."""
    salt_hex = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_hex.encode("utf-8"), 120_000)
    return f"pbkdf2_sha256${salt_hex}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Constant-time verification against stored PBKDF2 hash."""
    try:
        scheme, salt_hex, expected_hex = stored_hash.split("$", 2)
    except ValueError:
        return False
    if scheme != "pbkdf2_sha256":
        return False
    candidate = hash_password(password, salt=salt_hex).split("$", 2)[2]
    return hmac.compare_digest(candidate, expected_hex)


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or Path(os.environ.get("SER_DB_PATH", str(DB_PATH)))
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path | None = None) -> None:
    """Create tables and seed default User & Admin demo accounts if missing."""
    conn = get_connection(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'admin')),
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                last_login TEXT
            );

            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                username TEXT NOT NULL,
                filename TEXT NOT NULL,
                source_type TEXT NOT NULL,
                predicted_emotion TEXT NOT NULL,
                confidence REAL NOT NULL,
                probabilities_json TEXT NOT NULL,
                telemetry_json TEXT NOT NULL,
                model_arch TEXT NOT NULL,
                latency_ms REAL NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                actor TEXT NOT NULL,
                action TEXT NOT NULL,
                details TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )

        # Seed default Admin & User accounts for immediate login testing
        defaults = [
            ("admin", "System Administrator", "admin@ser-ai.local", "Admin@123", "admin"),
            ("user", "Demo Speech Analyst", "user@ser-ai.local", "User@123", "user"),
        ]
        for uname, full_name, email, pwd, role in defaults:
            existing = conn.execute("SELECT id FROM users WHERE username = ?", (uname,)).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO users (username, full_name, email, password_hash, role, is_active, created_at)
                    VALUES (?, ?, ?, ?, ?, 1, ?)
                    """,
                    (uname, full_name, email, hash_password(pwd), role, utc_now()),
                )
        conn.commit()
    finally:
        conn.close()


def log_audit(actor: str, action: str, details: str, db_path: Path | None = None) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(
            "INSERT INTO audit_logs (actor, action, details, created_at) VALUES (?, ?, ?, ?)",
            (actor, action, details, utc_now()),
        )
        conn.commit()
    finally:
        conn.close()


def authenticate_user(username: str, password: str, db_path: Path | None = None) -> dict | None:
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT * FROM users WHERE LOWER(username) = LOWER(?)", (username.strip(),)).fetchone()
        if row is None or not int(row["is_active"]):
            return None
        if not verify_password(password, row["password_hash"]):
            return None
        conn.execute("UPDATE users SET last_login = ? WHERE id = ?", (utc_now(), row["id"]))
        conn.commit()
        user = dict(row)
        user.pop("password_hash", None)
        return user
    finally:
        conn.close()


def get_user_by_id(user_id: int, db_path: Path | None = None) -> dict | None:
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT id, username, full_name, email, role, is_active, created_at, last_login FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
        return dict(row) if row and int(row["is_active"]) else None
    finally:
        conn.close()


def create_user(
    username: str,
    full_name: str,
    email: str,
    password: str,
    role: str = "user",
    db_path: Path | None = None,
) -> dict:
    if role not in {"user", "admin"}:
        raise ValueError("Role must be 'user' or 'admin'")
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            """
            INSERT INTO users (username, full_name, email, password_hash, role, is_active, created_at)
            VALUES (?, ?, ?, ?, ?, 1, ?)
            """,
            (username.strip(), full_name.strip(), email.strip(), hash_password(password), role, utc_now()),
        )
        conn.commit()
        return get_user_by_id(int(cur.lastrowid), db_path=db_path)  # type: ignore[return-value]
    finally:
        conn.close()


def save_prediction(
    user_id: int,
    username: str,
    filename: str,
    source_type: str,
    predicted_emotion: str,
    confidence: float,
    probabilities: dict[str, float],
    telemetry: dict[str, float],
    model_arch: str,
    latency_ms: float,
    db_path: Path | None = None,
) -> int:
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            """
            INSERT INTO predictions (
                user_id, username, filename, source_type, predicted_emotion,
                confidence, probabilities_json, telemetry_json, model_arch, latency_ms, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                username,
                filename,
                source_type,
                predicted_emotion,
                float(confidence),
                json.dumps(probabilities),
                json.dumps(telemetry),
                model_arch,
                round(float(latency_ms), 2),
                utc_now(),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def get_user_predictions(user_id: int, limit: int = 100, db_path: Path | None = None) -> list[dict]:
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT id, user_id, username, filename, source_type, predicted_emotion,
                   confidence, probabilities_json, telemetry_json, model_arch, latency_ms, created_at
            FROM predictions
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()
        return [_deserialize_prediction(dict(r)) for r in rows]
    finally:
        conn.close()


def _deserialize_prediction(item: dict) -> dict:
    item["probabilities"] = json.loads(item.pop("probabilities_json", "{}"))
    item["telemetry"] = json.loads(item.pop("telemetry_json", "{}"))
    return item


def get_admin_snapshot(db_path: Path | None = None) -> dict:
    conn = get_connection(db_path)
    try:
        users = [
            dict(r)
            for r in conn.execute(
                "SELECT id, username, full_name, email, role, is_active, created_at, last_login FROM users ORDER BY id ASC"
            ).fetchall()
        ]
        preds = [
            _deserialize_prediction(dict(r))
            for r in conn.execute(
                """
                SELECT id, user_id, username, filename, source_type, predicted_emotion,
                       confidence, probabilities_json, telemetry_json, model_arch, latency_ms, created_at
                FROM predictions
                ORDER BY id DESC
                LIMIT 200
                """
            ).fetchall()
        ]
        audits = [
            dict(r)
            for r in conn.execute(
                "SELECT id, actor, action, details, created_at FROM audit_logs ORDER BY id DESC LIMIT 80"
            ).fetchall()
        ]
        stats_row = conn.execute(
            "SELECT COUNT(*) AS total_preds, AVG(confidence) AS avg_conf, AVG(latency_ms) AS avg_latency FROM predictions"
        ).fetchone()
        emotion_counts = [
            dict(r)
            for r in conn.execute(
                "SELECT predicted_emotion AS emotion, COUNT(*) AS count FROM predictions GROUP BY predicted_emotion ORDER BY count DESC"
            ).fetchall()
        ]
        return {
            "users": users,
            "predictions": preds,
            "audit_logs": audits,
            "stats": {
                "total_users": len(users),
                "active_users": sum(1 for u in users if int(u["is_active"]) == 1),
                "total_predictions": int(stats_row["total_preds"] or 0),
                "avg_confidence": round(float(stats_row["avg_conf"] or 0.0), 4),
                "avg_latency_ms": round(float(stats_row["avg_latency"] or 0.0), 2),
                "emotion_distribution": emotion_counts,
            },
        }
    finally:
        conn.close()
