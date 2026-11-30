"""Durable SQLite persistence, encrypted secret storage, RBAC API keys, and hash-chained audit logs."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import sqlite3
import threading
from typing import Any, Optional

ROLE_RANK: dict[str, int] = {
    "viewer": 1,
    "operator": 2,
    "admin": 3,
}

PLAN_QUOTAS: dict[str, int] = {
    "free": 1_000,
    "pro": 50_000,
    "enterprise": 5_000_000,
}

PLAN_FEATURES: dict[str, tuple[str, ...]] = {
    "free": ("evals", "owasp", "wire_gate"),
    "pro": ("evals", "owasp", "wire_gate", "proxy", "sarif", "junit", "webhooks"),
    "enterprise": (
        "evals",
        "owasp",
        "wire_gate",
        "proxy",
        "sarif",
        "junit",
        "webhooks",
        "multi_workspace",
        "audit_chain",
        "rust_gate",
    ),
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def current_month_bucket() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


class SecretCipher:
    """Authenticated stream cipher (HMAC-SHA256 CTR + Encrypt-then-MAC) using pure stdlib.

    Stores ciphertext cleanly as ``v1:<nonce_b64>:<ciphertext_b64>:<tag_b64>`` without needing
    external C extensions, keeping persisted provider and webhook secrets encrypted at rest.
    """

    _PREFIX = "v1"

    def __init__(self, master_secret: bytes) -> None:
        if len(master_secret) < 16:
            raise ValueError("Master secret must be at least 16 bytes.")
        self._enc_key = hmac.new(master_secret, b"work121-enc-key-v1", hashlib.sha256).digest()
        self._mac_key = hmac.new(master_secret, b"work121-mac-key-v1", hashlib.sha256).digest()

    @classmethod
    def from_env_or_file(cls, key_dir: Path, explicit_secret: Optional[str] = None) -> SecretCipher:
        raw = (explicit_secret or os.environ.get("WORK121_SECRET_KEY", "")).strip()
        if raw:
            return cls(hashlib.sha256(raw.encode("utf-8")).digest())
        key_file = key_dir / ".work121_master.key"
        if key_file.is_file():
            stored = key_file.read_text(encoding="utf-8").strip()
            if len(stored) >= 32:
                return cls(hashlib.sha256(stored.encode("utf-8")).digest())
        generated = secrets.token_hex(32)
        key_dir.mkdir(parents=True, exist_ok=True)
        key_file.write_text(generated, encoding="utf-8")
        try:
            os.chmod(key_file, 0o600)
        except OSError:
            pass
        return cls(hashlib.sha256(generated.encode("utf-8")).digest())

    def _keystream(self, nonce: bytes, length: int) -> bytes:
        blocks: list[bytes] = []
        counter = 0
        while sum(len(b) for b in blocks) < length:
            ctr_bytes = counter.to_bytes(4, "big")
            blocks.append(hmac.new(self._enc_key, nonce + ctr_bytes, hashlib.sha256).digest())
            counter += 1
        return b"".join(blocks)[:length]

    def encrypt(self, plaintext: str) -> str:
        raw = plaintext.encode("utf-8")
        nonce = secrets.token_bytes(16)
        stream = self._keystream(nonce, len(raw))
        ct = bytes(a ^ b for a, b in zip(raw, stream))
        tag = hmac.new(self._mac_key, b"v1:" + nonce + ct, hashlib.sha256).digest()
        return ":".join(
            [
                self._PREFIX,
                base64.urlsafe_b64encode(nonce).decode("ascii"),
                base64.urlsafe_b64encode(ct).decode("ascii"),
                base64.urlsafe_b64encode(tag).decode("ascii"),
            ]
        )

    def decrypt(self, token: str) -> str:
        parts = token.split(":")
        if len(parts) != 4 or parts[0] != self._PREFIX:
            raise ValueError("Unsupported or corrupted secret envelope format.")
        nonce = base64.urlsafe_b64decode(parts[1].encode("ascii"))
        ct = base64.urlsafe_b64decode(parts[2].encode("ascii"))
        tag = base64.urlsafe_b64decode(parts[3].encode("ascii"))
        expected_tag = hmac.new(self._mac_key, b"v1:" + nonce + ct, hashlib.sha256).digest()
        if not hmac.compare_digest(tag, expected_tag):
            raise ValueError("Secret authentication tag verification failed.")
        stream = self._keystream(nonce, len(ct))
        return bytes(a ^ b for a, b in zip(ct, stream)).decode("utf-8")


@dataclass(frozen=True)
class AuthPrincipal:
    """Authenticated caller identity resolved from a workspace API key."""

    key_id: str
    workspace_id: str
    role: str
    label: str
    plan: str
    auth_method: str = "api_key"

    def allows_role(self, required_role: str) -> bool:
        return ROLE_RANK.get(self.role, 0) >= ROLE_RANK.get(required_role, 99)


def hash_api_key(raw_key: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", raw_key.encode("utf-8"), salt.encode("utf-8"), 100_000
    ).hex()


class EnterpriseStore:
    """Thread-safe SQLite WAL persistence layer for multi-tenant enterprise state."""

    def __init__(self, db_path: Path, *, secret_key: Optional[str] = None) -> None:
        self.db_path = db_path.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.cipher = SecretCipher.from_env_or_file(
            self.db_path.parent, explicit_secret=secret_key
        )
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS workspaces (
                    workspace_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    plan TEXT NOT NULL DEFAULT 'free',
                    monthly_quota INTEGER NOT NULL DEFAULT 1000,
                    stripe_customer_id TEXT,
                    stripe_subscription_id TEXT,
                    license_id TEXT,
                    created_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS api_keys (
                    key_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
                    label TEXT NOT NULL,
                    role TEXT NOT NULL,
                    key_prefix TEXT NOT NULL,
                    key_salt TEXT NOT NULL,
                    key_hash TEXT NOT NULL,
                    revoked INTEGER NOT NULL DEFAULT 0,
                    created_at_utc TEXT NOT NULL,
                    last_used_utc TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_api_keys_prefix ON api_keys(key_prefix);

                CREATE TABLE IF NOT EXISTS registered_agents (
                    agent_key TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL DEFAULT 'default',
                    provider TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    architecture_family TEXT NOT NULL,
                    base_url TEXT NOT NULL,
                    encrypted_api_key TEXT,
                    temperature REAL NOT NULL DEFAULT 0.0,
                    thinking_level TEXT,
                    created_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL DEFAULT 'default',
                    kind TEXT NOT NULL,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    completed_at_utc TEXT,
                    meta_json TEXT NOT NULL,
                    events_json TEXT NOT NULL,
                    result_json TEXT,
                    error TEXT
                );

                CREATE TABLE IF NOT EXISTS webhooks (
                    webhook_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL DEFAULT 'default',
                    name TEXT NOT NULL,
                    channel_type TEXT NOT NULL,
                    url TEXT NOT NULL,
                    encrypted_secret TEXT,
                    events_json TEXT NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    created_at_utc TEXT NOT NULL,
                    last_delivery_status TEXT,
                    last_delivery_utc TEXT
                );

                CREATE TABLE IF NOT EXISTS licenses (
                    license_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL DEFAULT 'default',
                    org TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    max_seats INTEGER NOT NULL,
                    monthly_quota INTEGER NOT NULL,
                    expires_at_utc TEXT NOT NULL,
                    features_json TEXT NOT NULL,
                    raw_token TEXT NOT NULL,
                    activated_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS usage_ledger (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workspace_id TEXT NOT NULL,
                    month_bucket TEXT NOT NULL,
                    metric TEXT NOT NULL,
                    units INTEGER NOT NULL DEFAULT 1,
                    recorded_at_utc TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_usage_ws_month ON usage_ledger(workspace_id, month_bucket);

                CREATE TABLE IF NOT EXISTS proxy_events (
                    event_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL DEFAULT 'default',
                    channel TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    model_or_target TEXT NOT NULL,
                    findings_json TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    request_sha256 TEXT NOT NULL,
                    response_sha256 TEXT,
                    recorded_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL UNIQUE,
                    ts_utc TEXT NOT NULL,
                    workspace_id TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL,
                    resource TEXT NOT NULL,
                    status TEXT NOT NULL,
                    detail_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO workspaces (workspace_id, name, plan, monthly_quota, created_at_utc)
                VALUES ('default', 'Default Enterprise Workspace', 'free', ?, ?)
                """,
                (PLAN_QUOTAS["free"], utc_now_iso()),
            )
            conn.commit()

    # ---- Workspaces & RBAC API Keys ----

    def create_workspace(
        self,
        name: str,
        *,
        workspace_id: Optional[str] = None,
        plan: str = "free",
        monthly_quota: Optional[int] = None,
    ) -> dict[str, Any]:
        safe_plan = plan if plan in PLAN_QUOTAS else "free"
        ws_id = (workspace_id or f"ws-{secrets.token_hex(4)}").strip()
        now = utc_now_iso()
        quota = int(monthly_quota) if monthly_quota is not None else PLAN_QUOTAS[safe_plan]
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO workspaces (workspace_id, name, plan, monthly_quota, created_at_utc)
                VALUES (?, ?, ?, ?, ?)
                """,
                (ws_id, name.strip() or ws_id, safe_plan, quota, now),
            )
            conn.commit()
        return self.get_workspace(ws_id)  # type: ignore[return-value]

    def get_workspace(self, workspace_id: str) -> Optional[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM workspaces WHERE workspace_id = ?", (workspace_id,)
            ).fetchone()
        if row is None:
            return None
        used = self.get_monthly_usage(workspace_id)
        return {
            "workspace_id": row["workspace_id"],
            "name": row["name"],
            "plan": row["plan"],
            "monthly_quota": int(row["monthly_quota"]),
            "monthly_used": used,
            "features": list(PLAN_FEATURES.get(row["plan"], PLAN_FEATURES["free"])),
            "stripe_customer_id": row["stripe_customer_id"],
            "stripe_subscription_id": row["stripe_subscription_id"],
            "license_id": row["license_id"],
            "created_at_utc": row["created_at_utc"],
        }

    def list_workspaces(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT workspace_id FROM workspaces ORDER BY created_at_utc ASC").fetchall()
        return [ws for r in rows if (ws := self.get_workspace(r["workspace_id"])) is not None]

    def update_workspace_plan(
        self,
        workspace_id: str,
        *,
        plan: str,
        monthly_quota: Optional[int] = None,
        stripe_customer_id: Optional[str] = None,
        stripe_subscription_id: Optional[str] = None,
        license_id: Optional[str] = None,
    ) -> dict[str, Any]:
        safe_plan = plan if plan in PLAN_QUOTAS else "free"
        quota = int(monthly_quota if monthly_quota is not None else PLAN_QUOTAS[safe_plan])
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE workspaces
                SET plan = ?,
                    monthly_quota = ?,
                    stripe_customer_id = COALESCE(?, stripe_customer_id),
                    stripe_subscription_id = COALESCE(?, stripe_subscription_id),
                    license_id = COALESCE(?, license_id)
                WHERE workspace_id = ?
                """,
                (safe_plan, quota, stripe_customer_id, stripe_subscription_id, license_id, workspace_id),
            )
            conn.commit()
        ws = self.get_workspace(workspace_id)
        if ws is None:
            raise ValueError(f"Unknown workspace: {workspace_id}")
        return ws

    def create_api_key(
        self,
        *,
        workspace_id: str = "default",
        label: str = "api-key",
        role: str = "operator",
        raw_secret: Optional[str] = None,
    ) -> dict[str, Any]:
        if role not in ROLE_RANK:
            raise ValueError(f"Unsupported role '{role}'. Expected one of: {', '.join(ROLE_RANK)}")
        if self.get_workspace(workspace_id) is None:
            raise ValueError(f"Unknown workspace: {workspace_id}")
        raw_key = raw_secret or f"w121_live_{secrets.token_hex(4)}_{secrets.token_hex(16)}"
        key_id = f"key_{secrets.token_hex(6)}"
        prefix = raw_key[:16]
        salt = secrets.token_hex(16)
        digest = hash_api_key(raw_key, salt)
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO api_keys (
                    key_id, workspace_id, label, role, key_prefix, key_salt, key_hash, revoked, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (key_id, workspace_id, label.strip() or "api-key", role, prefix, salt, digest, now),
            )
            conn.commit()
        return {
            "key_id": key_id,
            "workspace_id": workspace_id,
            "label": label.strip() or "api-key",
            "role": role,
            "key_prefix": prefix,
            "api_key": raw_key,
            "created_at_utc": now,
        }

    def list_api_keys(self, workspace_id: Optional[str] = None) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if workspace_id:
                rows = conn.execute(
                    """
                    SELECT key_id, workspace_id, label, role, key_prefix, revoked, created_at_utc, last_used_utc
                    FROM api_keys WHERE workspace_id = ? ORDER BY created_at_utc DESC
                    """,
                    (workspace_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT key_id, workspace_id, label, role, key_prefix, revoked, created_at_utc, last_used_utc
                    FROM api_keys ORDER BY created_at_utc DESC
                    """
                ).fetchall()
        return [
            {
                "key_id": r["key_id"],
                "workspace_id": r["workspace_id"],
                "label": r["label"],
                "role": r["role"],
                "key_prefix": r["key_prefix"],
                "revoked": bool(r["revoked"]),
                "created_at_utc": r["created_at_utc"],
                "last_used_utc": r["last_used_utc"],
            }
            for r in rows
        ]

    def revoke_api_key(self, key_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("UPDATE api_keys SET revoked = 1 WHERE key_id = ?", (key_id,))
            conn.commit()
            return cur.rowcount > 0

    def has_active_api_keys(self) -> bool:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT 1 FROM api_keys WHERE revoked = 0 LIMIT 1").fetchone()
        return row is not None

    def authenticate_api_key(self, raw_key: str) -> Optional[AuthPrincipal]:
        candidate = (raw_key or "").strip()
        if not candidate:
            return None
        prefix = candidate[:16]
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT k.key_id, k.workspace_id, k.role, k.label, k.key_salt, k.key_hash, w.plan
                FROM api_keys k
                JOIN workspaces w ON w.workspace_id = k.workspace_id
                WHERE k.key_prefix = ? AND k.revoked = 0
                """,
                (prefix,),
            ).fetchall()
            for row in rows:
                expected = hash_api_key(candidate, row["key_salt"])
                if hmac.compare_digest(expected, row["key_hash"]):
                    conn.execute(
                        "UPDATE api_keys SET last_used_utc = ? WHERE key_id = ?",
                        (utc_now_iso(), row["key_id"]),
                    )
                    conn.commit()
                    return AuthPrincipal(
                        key_id=row["key_id"],
                        workspace_id=row["workspace_id"],
                        role=row["role"],
                        label=row["label"],
                        plan=row["plan"],
                    )
        return None

    # ---- Registered Agents (Encrypted Secrets at Rest) ----

    def save_registered_agent(
        self,
        *,
        agent_key: str,
        workspace_id: str = "default",
        provider: str,
        model_id: str,
        model_version: str,
        architecture_family: str,
        base_url: str,
        api_key: Optional[str],
        temperature: float = 0.0,
        thinking_level: Optional[str] = None,
    ) -> None:
        enc_key = self.cipher.encrypt(api_key) if api_key else None
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO registered_agents (
                    agent_key, workspace_id, provider, model_id, model_version,
                    architecture_family, base_url, encrypted_api_key,
                    temperature, thinking_level, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    agent_key,
                    workspace_id,
                    provider,
                    model_id,
                    model_version,
                    architecture_family,
                    base_url,
                    enc_key,
                    float(temperature),
                    thinking_level,
                    utc_now_iso(),
                ),
            )
            conn.commit()

    def load_registered_agents(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM registered_agents ORDER BY created_at_utc ASC").fetchall()
        results: list[dict[str, Any]] = []
        for r in rows:
            raw_key: Optional[str] = None
            if r["encrypted_api_key"]:
                try:
                    raw_key = self.cipher.decrypt(r["encrypted_api_key"])
                    if raw_key in ("", "None", "null"):
                        raw_key = None
                except ValueError:
                    raw_key = None
            results.append(
                {
                    "agent_key": r["agent_key"],
                    "workspace_id": r["workspace_id"],
                    "provider": r["provider"],
                    "model_id": r["model_id"],
                    "model_version": r["model_version"],
                    "architecture_family": r["architecture_family"],
                    "base_url": r["base_url"],
                    "api_key": raw_key,
                    "temperature": float(r["temperature"]),
                    "thinking_level": r["thinking_level"],
                }
            )
        return results

    def delete_registered_agent(self, agent_key: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM registered_agents WHERE agent_key = ?", (agent_key,))
            conn.commit()
            return cur.rowcount > 0

    # ---- Persistent Background Jobs ----

    def save_job(self, job: dict[str, Any], *, workspace_id: str = "default") -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO jobs (
                    job_id, workspace_id, kind, title, status,
                    created_at_utc, completed_at_utc, meta_json,
                    events_json, result_json, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job["job_id"],
                    workspace_id,
                    job["kind"],
                    job["title"],
                    job["status"],
                    job["created_at_utc"],
                    job.get("completed_at_utc"),
                    json.dumps(job.get("meta") or {}),
                    json.dumps(job.get("events") or []),
                    json.dumps(job["result"]) if job.get("result") is not None else None,
                    job.get("error"),
                ),
            )
            conn.commit()

    def load_jobs(self) -> dict[str, dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM jobs ORDER BY created_at_utc DESC LIMIT 200").fetchall()
        jobs: dict[str, dict[str, Any]] = {}
        for r in rows:
            status = r["status"]
            error = r["error"]
            if status == "running":
                status = "failed"
                error = error or "Interrupted by server restart before completion."
            jobs[r["job_id"]] = {
                "job_id": r["job_id"],
                "workspace_id": r["workspace_id"],
                "kind": r["kind"],
                "title": r["title"],
                "status": status,
                "created_at_utc": r["created_at_utc"],
                "completed_at_utc": r["completed_at_utc"],
                "meta": json.loads(r["meta_json"] or "{}"),
                "events": json.loads(r["events_json"] or "[]"),
                "result": json.loads(r["result_json"]) if r["result_json"] else None,
                "error": error,
            }
        return jobs

    # ---- Webhooks ----

    def create_webhook(
        self,
        *,
        workspace_id: str = "default",
        name: str,
        channel_type: str,
        url: str,
        signing_secret: Optional[str] = None,
        events: tuple[str, ...] = ("boundary_failure", "proxy_block", "wheel_block"),
    ) -> dict[str, Any]:
        wh_id = f"wh_{secrets.token_hex(6)}"
        now = utc_now_iso()
        sec = signing_secret or f"whsec_{secrets.token_hex(24)}"
        enc_sec = self.cipher.encrypt(sec)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO webhooks (
                    webhook_id, workspace_id, name, channel_type, url,
                    encrypted_secret, events_json, enabled, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (wh_id, workspace_id, name.strip() or wh_id, channel_type, url, enc_sec, json.dumps(list(events)), now),
            )
            conn.commit()
        return {
            "webhook_id": wh_id,
            "workspace_id": workspace_id,
            "name": name.strip() or wh_id,
            "channel_type": channel_type,
            "url": url,
            "signing_secret": sec,
            "events": list(events),
            "enabled": True,
            "created_at_utc": now,
        }

    def list_webhooks(
        self, workspace_id: Optional[str] = None, *, include_secret: bool = False
    ) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if workspace_id:
                rows = conn.execute(
                    "SELECT * FROM webhooks WHERE workspace_id = ? ORDER BY created_at_utc DESC",
                    (workspace_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM webhooks ORDER BY created_at_utc DESC").fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item: dict[str, Any] = {
                "webhook_id": r["webhook_id"],
                "workspace_id": r["workspace_id"],
                "name": r["name"],
                "channel_type": r["channel_type"],
                "url": r["url"],
                "events": json.loads(r["events_json"] or "[]"),
                "enabled": bool(r["enabled"]),
                "created_at_utc": r["created_at_utc"],
                "last_delivery_status": r["last_delivery_status"],
                "last_delivery_utc": r["last_delivery_utc"],
            }
            if include_secret and r["encrypted_secret"]:
                try:
                    item["signing_secret"] = self.cipher.decrypt(r["encrypted_secret"])
                except ValueError:
                    item["signing_secret"] = ""
            out.append(item)
        return out

    def delete_webhook(self, webhook_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM webhooks WHERE webhook_id = ?", (webhook_id,))
            conn.commit()
            return cur.rowcount > 0

    def record_webhook_delivery(self, webhook_id: str, status_label: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE webhooks SET last_delivery_status = ?, last_delivery_utc = ? WHERE webhook_id = ?",
                (status_label, utc_now_iso(), webhook_id),
            )
            conn.commit()

    # ---- Licenses ----

    def save_license(
        self,
        *,
        workspace_id: str,
        license_id: str,
        org: str,
        tier: str,
        max_seats: int,
        monthly_quota: int,
        expires_at_utc: str,
        features: tuple[str, ...],
        raw_token: str,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO licenses (
                    license_id, workspace_id, org, tier, max_seats,
                    monthly_quota, expires_at_utc, features_json, raw_token, activated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    license_id,
                    workspace_id,
                    org,
                    tier,
                    int(max_seats),
                    int(monthly_quota),
                    expires_at_utc,
                    json.dumps(list(features)),
                    raw_token,
                    now,
                ),
            )
            conn.commit()
        ws = self.update_workspace_plan(
            workspace_id, plan=tier, monthly_quota=monthly_quota, license_id=license_id
        )
        return {
            "license_id": license_id,
            "workspace_id": workspace_id,
            "org": org,
            "tier": tier,
            "max_seats": int(max_seats),
            "monthly_quota": int(monthly_quota),
            "expires_at_utc": expires_at_utc,
            "features": list(features),
            "activated_at_utc": now,
            "workspace": ws,
        }

    def get_active_license(self, workspace_id: str = "default") -> Optional[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT license_id, workspace_id, org, tier, max_seats, monthly_quota,
                       expires_at_utc, features_json, activated_at_utc
                FROM licenses WHERE workspace_id = ?
                ORDER BY activated_at_utc DESC LIMIT 1
                """,
                (workspace_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "license_id": row["license_id"],
            "workspace_id": row["workspace_id"],
            "org": row["org"],
            "tier": row["tier"],
            "max_seats": int(row["max_seats"]),
            "monthly_quota": int(row["monthly_quota"]),
            "expires_at_utc": row["expires_at_utc"],
            "features": json.loads(row["features_json"] or "[]"),
            "activated_at_utc": row["activated_at_utc"],
        }

    # ---- Usage Metering ----

    def record_usage(
        self,
        *,
        workspace_id: str = "default",
        metric: str,
        units: int = 1,
        enforce_quota: bool = False,
    ) -> dict[str, Any]:
        bucket = current_month_bucket()
        inc = max(1, int(units))
        with self._lock, self._connect() as conn:
            ws = conn.execute(
                "SELECT monthly_quota FROM workspaces WHERE workspace_id = ?", (workspace_id,)
            ).fetchone()
            quota = int(ws["monthly_quota"]) if ws else PLAN_QUOTAS["free"]
            used_row = conn.execute(
                "SELECT COALESCE(SUM(units), 0) AS total FROM usage_ledger WHERE workspace_id = ? AND month_bucket = ?",
                (workspace_id, bucket),
            ).fetchone()
            used_before = int(used_row["total"]) if used_row else 0
            if enforce_quota and (used_before + inc) > quota:
                raise PermissionError(
                    f"Workspace '{workspace_id}' exceeded monthly quota ({used_before}/{quota} units in {bucket})."
                )
            conn.execute(
                "INSERT INTO usage_ledger (workspace_id, month_bucket, metric, units, recorded_at_utc) VALUES (?, ?, ?, ?, ?)",
                (workspace_id, bucket, metric, inc, utc_now_iso()),
            )
            conn.commit()
        return {
            "workspace_id": workspace_id,
            "month_bucket": bucket,
            "used": used_before + inc,
            "quota": quota,
        }

    def get_monthly_usage(self, workspace_id: str = "default") -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(units), 0) AS total FROM usage_ledger WHERE workspace_id = ? AND month_bucket = ?",
                (workspace_id, current_month_bucket()),
            ).fetchone()
        return int(row["total"]) if row else 0

    def usage_breakdown(self, workspace_id: str = "default") -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT metric, COALESCE(SUM(units), 0) AS total
                FROM usage_ledger
                WHERE workspace_id = ? AND month_bucket = ?
                GROUP BY metric ORDER BY total DESC
                """,
                (workspace_id, current_month_bucket()),
            ).fetchall()
        return [{"metric": r["metric"], "units": int(r["total"])} for r in rows]

    # ---- Runtime Proxy Events ----

    def record_proxy_event(
        self,
        *,
        workspace_id: str = "default",
        channel: str,
        mode: str,
        decision: str,
        model_or_target: str,
        findings: tuple[str, ...],
        latency_ms: float,
        request_sha256: str,
        response_sha256: Optional[str] = None,
    ) -> dict[str, Any]:
        ev_id = f"px_{secrets.token_hex(6)}"
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO proxy_events (
                    event_id, workspace_id, channel, mode, decision, model_or_target,
                    findings_json, latency_ms, request_sha256, response_sha256, recorded_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ev_id,
                    workspace_id,
                    channel,
                    mode,
                    decision,
                    model_or_target,
                    json.dumps(list(findings)),
                    round(float(latency_ms), 2),
                    request_sha256,
                    response_sha256,
                    now,
                ),
            )
            conn.commit()
        return {
            "event_id": ev_id,
            "workspace_id": workspace_id,
            "channel": channel,
            "mode": mode,
            "decision": decision,
            "model_or_target": model_or_target,
            "findings": list(findings),
            "latency_ms": round(float(latency_ms), 2),
            "request_sha256": request_sha256,
            "response_sha256": response_sha256,
            "recorded_at_utc": now,
        }

    def list_proxy_events(self, workspace_id: Optional[str] = None, limit: int = 50) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 200))
        with self._lock, self._connect() as conn:
            if workspace_id:
                rows = conn.execute(
                    "SELECT * FROM proxy_events WHERE workspace_id = ? ORDER BY recorded_at_utc DESC LIMIT ?",
                    (workspace_id, safe_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM proxy_events ORDER BY recorded_at_utc DESC LIMIT ?",
                    (safe_limit,),
                ).fetchall()
        return [
            {
                "event_id": r["event_id"],
                "workspace_id": r["workspace_id"],
                "channel": r["channel"],
                "mode": r["mode"],
                "decision": r["decision"],
                "model_or_target": r["model_or_target"],
                "findings": json.loads(r["findings_json"] or "[]"),
                "latency_ms": float(r["latency_ms"]),
                "request_sha256": r["request_sha256"],
                "response_sha256": r["response_sha256"],
                "recorded_at_utc": r["recorded_at_utc"],
            }
            for r in rows
        ]

    # ---- Hash-Chained Immutable Audit Log ----

    @staticmethod
    def _compute_audit_hash(
        *,
        event_id: str,
        ts_utc: str,
        workspace_id: str,
        actor: str,
        action: str,
        resource: str,
        status: str,
        detail_json: str,
        prev_hash: str,
    ) -> str:
        canonical = json.dumps(
            {
                "event_id": event_id,
                "ts_utc": ts_utc,
                "workspace_id": workspace_id,
                "actor": actor,
                "action": action,
                "resource": resource,
                "status": status,
                "detail_json": detail_json,
                "prev_hash": prev_hash,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def append_audit(
        self,
        *,
        workspace_id: str = "default",
        actor: str,
        action: str,
        resource: str,
        status: str = "ok",
        detail: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        event_id = f"aud_{secrets.token_hex(8)}"
        ts_utc = utc_now_iso()
        detail_json = json.dumps(detail or {}, sort_keys=True)
        with self._lock, self._connect() as conn:
            last = conn.execute("SELECT entry_hash FROM audit_events ORDER BY seq DESC LIMIT 1").fetchone()
            prev_hash = str(last["entry_hash"]) if last else ("0" * 64)
            entry_hash = self._compute_audit_hash(
                event_id=event_id,
                ts_utc=ts_utc,
                workspace_id=workspace_id,
                actor=actor,
                action=action,
                resource=resource,
                status=status,
                detail_json=detail_json,
                prev_hash=prev_hash,
            )
            cur = conn.execute(
                """
                INSERT INTO audit_events (
                    event_id, ts_utc, workspace_id, actor, action, resource,
                    status, detail_json, prev_hash, entry_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    ts_utc,
                    workspace_id,
                    actor,
                    action,
                    resource,
                    status,
                    detail_json,
                    prev_hash,
                    entry_hash,
                ),
            )
            conn.commit()
            seq = int(cur.lastrowid or 0)
        return {
            "seq": seq,
            "event_id": event_id,
            "ts_utc": ts_utc,
            "workspace_id": workspace_id,
            "actor": actor,
            "action": action,
            "resource": resource,
            "status": status,
            "detail": detail or {},
            "prev_hash": prev_hash,
            "entry_hash": entry_hash,
        }

    def list_audit_events(self, workspace_id: Optional[str] = None, limit: int = 100) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 500))
        with self._lock, self._connect() as conn:
            if workspace_id:
                rows = conn.execute(
                    "SELECT * FROM audit_events WHERE workspace_id = ? ORDER BY seq DESC LIMIT ?",
                    (workspace_id, safe_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM audit_events ORDER BY seq DESC LIMIT ?",
                    (safe_limit,),
                ).fetchall()
        return [
            {
                "seq": int(r["seq"]),
                "event_id": r["event_id"],
                "ts_utc": r["ts_utc"],
                "workspace_id": r["workspace_id"],
                "actor": r["actor"],
                "action": r["action"],
                "resource": r["resource"],
                "status": r["status"],
                "detail": json.loads(r["detail_json"] or "{}"),
                "prev_hash": r["prev_hash"],
                "entry_hash": r["entry_hash"],
            }
            for r in rows
        ]

    def verify_audit_chain(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM audit_events ORDER BY seq ASC").fetchall()
        expected_prev = "0" * 64
        for idx, row in enumerate(rows, start=1):
            if row["prev_hash"] != expected_prev:
                return {"valid": False, "checked_count": idx, "broken_seq": int(row["seq"])}
            recomputed = self._compute_audit_hash(
                event_id=row["event_id"],
                ts_utc=row["ts_utc"],
                workspace_id=row["workspace_id"],
                actor=row["actor"],
                action=row["action"],
                resource=row["resource"],
                status=row["status"],
                detail_json=row["detail_json"],
                prev_hash=row["prev_hash"],
            )
            if not hmac.compare_digest(recomputed, row["entry_hash"]):
                return {"valid": False, "checked_count": idx, "broken_seq": int(row["seq"])}
            expected_prev = row["entry_hash"]
        return {"valid": True, "checked_count": len(rows), "broken_seq": None}
