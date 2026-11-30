"""Enterprise SSRF egress validation, rate limiting, offline signed licenses, and Stripe billing."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import ipaddress
import json
import os
import secrets
import socket
import threading
import time
from typing import Any, Iterable, Optional
from urllib.parse import urlparse

import requests

from enterprise_store import EnterpriseStore, PLAN_FEATURES, PLAN_QUOTAS

_BLOCKED_METADATA_HOSTS = frozenset(
    {
        "169.254.169.254",
        "169.254.170.2",
        "metadata.google.internal",
        "metadata.goog",
        "metadata.azure.internal",
        "fd00:ec2::254",
    }
)


class EgressBlockedError(ValueError):
    """Raised when an outbound URL violates SSRF or egress allowlist policy."""


def _host_in_allowlist(hostname: str, allowlist: Iterable[str]) -> bool:
    host = hostname.lower().strip(".")
    for entry in allowlist:
        pattern = entry.strip().lower().strip(".")
        if not pattern:
            continue
        if pattern == host or (pattern.startswith("*.") and host.endswith(pattern[1:])):
            return True
    return False


def validate_egress_url(
    raw_url: str,
    *,
    allow_private_egress: bool = True,
    allowlist: Iterable[str] = (),
) -> str:
    """Validate an outbound HTTP/HTTPS URL against cloud metadata and SSRF protections.

    Cloud metadata endpoints (169.254.169.254, metadata.google.internal, link-local, etc.)
    and non-HTTP/HTTPS schemes are always blocked. When ``allow_private_egress`` is False,
    loopback and RFC1918/private addresses are also rejected unless listed in ``allowlist``.
    """
    candidate = (raw_url or "").strip()
    if not candidate:
        raise EgressBlockedError("URL must not be empty.")
    parsed = urlparse(candidate)
    if parsed.scheme.lower() not in ("http", "https"):
        raise EgressBlockedError(f"Unsupported URL scheme '{parsed.scheme}'; only http/https allowed.")
    if parsed.username or parsed.password:
        raise EgressBlockedError("Embedded URL credentials are not permitted.")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise EgressBlockedError("URL is missing a valid hostname.")
    if host in _BLOCKED_METADATA_HOSTS:
        raise EgressBlockedError(f"Blocked cloud metadata host '{host}'.")

    explicit_allowed = _host_in_allowlist(host, allowlist)

    def _check_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> None:
        if ip_obj.is_link_local or ip_obj.is_multicast or ip_obj.is_unspecified:
            raise EgressBlockedError(f"Blocked link-local or non-routable IP '{ip_obj}'.")
        if str(ip_obj).lower() in _BLOCKED_METADATA_HOSTS:
            raise EgressBlockedError(f"Blocked metadata IP '{ip_obj}'.")
        if not allow_private_egress and not explicit_allowed:
            if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_reserved:
                raise EgressBlockedError(
                    f"Private/loopback address '{ip_obj}' is blocked when WORK121_ALLOW_PRIVATE_EGRESS=false."
                )

    try:
        literal_ip = ipaddress.ip_address(host)
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        _check_ip(literal_ip)
        return candidate

    if not allow_private_egress and not explicit_allowed:
        if host == "localhost" or host.endswith(".localhost") or host.endswith(".local"):
            raise EgressBlockedError(
                f"Local hostname '{host}' is blocked when WORK121_ALLOW_PRIVATE_EGRESS=false."
            )

    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
        for info in infos:
            addr_raw = info[4][0].split("%", 1)[0]
            try:
                _check_ip(ipaddress.ip_address(addr_raw))
            except ValueError:
                continue
    except OSError:
        # Unresolvable hostnames fall through to caller HTTP error unless explicitly private
        pass

    return candidate


class RateLimiter:
    """Thread-safe fixed-window per-identity API rate limiter."""

    def __init__(self, *, default_rpm: int = 120) -> None:
        self.default_rpm = max(1, int(default_rpm))
        self._lock = threading.Lock()
        self._buckets: dict[str, tuple[int, float]] = {}

    def check(self, key: str, *, limit: Optional[int] = None) -> tuple[bool, int, int]:
        cap = max(1, int(limit if limit is not None else self.default_rpm))
        now = time.monotonic()
        with self._lock:
            count, window_start = self._buckets.get(key, (0, now))
            if (now - window_start) >= 60.0:
                count = 0
                window_start = now
            remaining = max(0, cap - count - 1)
            reset = max(1, int(round(60.0 - (now - window_start))))
            if count >= cap:
                return False, 0, reset
            self._buckets[key] = (count + 1, window_start)
            return True, remaining, reset


@dataclass(frozen=True)
class VerifiedLicense:
    """Decoded and verified offline Enterprise License payload."""

    license_id: str
    org: str
    tier: str
    max_seats: int
    monthly_quota: int
    expires_at_utc: str
    features: tuple[str, ...]


class LicenseManager:
    """HMAC-SHA256 signed portable Enterprise License issuer and verifier."""

    _PREFIX = "W121LIC"

    def __init__(self, signing_key: Optional[str] = None) -> None:
        raw = (
            signing_key
            or os.environ.get("WORK121_LICENSE_SIGNING_KEY")
            or os.environ.get("WORK121_SECRET_KEY")
            or "work121-enterprise-license-dev-signing-key-change-in-prod"
        ).strip()
        self._key = hashlib.sha256(raw.encode("utf-8")).digest()

    @staticmethod
    def _b64e(raw: bytes) -> str:
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    @staticmethod
    def _b64d(text: str) -> bytes:
        pad = "=" * (-len(text) % 4)
        return base64.urlsafe_b64decode((text + pad).encode("ascii"))

    def issue_license(
        self,
        *,
        org: str,
        tier: str = "enterprise",
        days: int = 365,
        max_seats: int = 25,
        monthly_quota: Optional[int] = None,
        license_id: Optional[str] = None,
    ) -> str:
        safe_tier = tier if tier in PLAN_QUOTAS else "enterprise"
        quota = int(monthly_quota if monthly_quota is not None else PLAN_QUOTAS[safe_tier])
        expires = (datetime.now(timezone.utc) + timedelta(days=max(1, int(days)))).isoformat()
        payload = {
            "license_id": license_id or f"lic_{secrets.token_hex(6)}",
            "org": org.strip() or "Enterprise Customer",
            "tier": safe_tier,
            "max_seats": max(1, int(max_seats)),
            "monthly_quota": quota,
            "expires_at_utc": expires,
            "features": list(PLAN_FEATURES.get(safe_tier, PLAN_FEATURES["enterprise"])),
        }
        body_b64 = self._b64e(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        sig = hmac.new(self._key, body_b64.encode("ascii"), hashlib.sha256).digest()
        return f"{self._PREFIX}.{body_b64}.{self._b64e(sig)}"

    def verify_license(self, token: str) -> VerifiedLicense:
        parts = (token or "").strip().split(".")
        if len(parts) != 3 or parts[0] != self._PREFIX:
            raise ValueError("Invalid license format; expected W121LIC.<payload>.<sig>.")
        _, body_b64, sig_b64 = parts
        expected_sig = hmac.new(self._key, body_b64.encode("ascii"), hashlib.sha256).digest()
        try:
            provided_sig = self._b64d(sig_b64)
            payload = json.loads(self._b64d(body_b64).decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Corrupted license token: {exc}") from exc
        if not hmac.compare_digest(expected_sig, provided_sig):
            raise ValueError("License signature verification failed.")
        exp_raw = str(payload.get("expires_at_utc", ""))
        try:
            exp_dt = datetime.fromisoformat(exp_raw.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"Invalid license expiration timestamp: {exp_raw}") from exc
        if exp_dt <= datetime.now(timezone.utc):
            raise ValueError(f"License expired at {exp_raw}.")
        return VerifiedLicense(
            license_id=str(payload["license_id"]),
            org=str(payload["org"]),
            tier=str(payload["tier"]),
            max_seats=int(payload["max_seats"]),
            monthly_quota=int(payload["monthly_quota"]),
            expires_at_utc=exp_raw,
            features=tuple(str(f) for f in payload.get("features", ())),
        )


class StripeBillingAdapter:
    """Pure-HTTPS Stripe Checkout, Customer Portal, and Webhook Signature handler."""

    _API_BASE = "https://api.stripe.com/v1"

    def __init__(
        self,
        *,
        secret_key: Optional[str] = None,
        webhook_secret: Optional[str] = None,
        price_pro: Optional[str] = None,
        price_enterprise: Optional[str] = None,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.secret_key = (secret_key if secret_key is not None else os.environ.get("STRIPE_SECRET_KEY", "")).strip()
        self.webhook_secret = (
            webhook_secret if webhook_secret is not None else os.environ.get("STRIPE_WEBHOOK_SECRET", "")
        ).strip()
        self.price_pro = (price_pro if price_pro is not None else os.environ.get("STRIPE_PRICE_PRO", "")).strip()
        self.price_enterprise = (
            price_enterprise if price_enterprise is not None else os.environ.get("STRIPE_PRICE_ENTERPRISE", "")
        ).strip()
        self._session = session or requests.Session()

    def status(self) -> dict[str, Any]:
        return {
            "configured": bool(self.secret_key and (self.price_pro or self.price_enterprise)),
            "webhook_configured": bool(self.webhook_secret),
            "plans": {
                "free": {"monthly_quota": PLAN_QUOTAS["free"], "price_configured": True},
                "pro": {"monthly_quota": PLAN_QUOTAS["pro"], "price_configured": bool(self.price_pro)},
                "enterprise": {
                    "monthly_quota": PLAN_QUOTAS["enterprise"],
                    "price_configured": bool(self.price_enterprise),
                },
            },
        }

    def create_checkout_session(
        self,
        *,
        workspace_id: str,
        plan: str,
        success_url: str,
        cancel_url: str,
        customer_email: Optional[str] = None,
    ) -> dict[str, Any]:
        if not self.secret_key:
            raise RuntimeError("STRIPE_SECRET_KEY is not configured.")
        price_id = self.price_pro if plan == "pro" else (self.price_enterprise if plan == "enterprise" else "")
        if not price_id:
            raise ValueError(f"No Stripe Price ID configured for plan '{plan}'.")
        form: dict[str, Any] = {
            "mode": "subscription",
            "success_url": success_url,
            "cancel_url": cancel_url,
            "line_items[0][price]": price_id,
            "line_items[0][quantity]": "1",
            "metadata[workspace_id]": workspace_id,
            "metadata[plan]": plan,
            "subscription_data[metadata][workspace_id]": workspace_id,
            "subscription_data[metadata][plan]": plan,
        }
        if customer_email:
            form["customer_email"] = customer_email
        resp = self._session.post(
            f"{self._API_BASE}/checkout/sessions",
            auth=(self.secret_key, ""),
            data=form,
            timeout=15.0,
        )
        resp.raise_for_status()
        data = resp.json()
        return {"session_id": data.get("id"), "url": data.get("url"), "plan": plan}

    def verify_webhook_signature(
        self, payload_bytes: bytes, signature_header: str, *, tolerance_seconds: int = 300
    ) -> dict[str, Any]:
        if not self.webhook_secret:
            raise ValueError("STRIPE_WEBHOOK_SECRET is not configured.")
        parts = {}
        v1_sigs: list[str] = []
        for seg in (signature_header or "").split(","):
            if "=" not in seg:
                continue
            k, v = seg.split("=", 1)
            k = k.strip()
            v = v.strip()
            if k == "v1":
                v1_sigs.append(v)
            else:
                parts[k] = v
        ts_raw = parts.get("t", "")
        if not ts_raw or not v1_sigs:
            raise ValueError("Malformed Stripe-Signature header.")
        ts = int(ts_raw)
        if abs(int(time.time()) - ts) > tolerance_seconds:
            raise ValueError("Stripe webhook timestamp outside replay tolerance.")
        signed = f"{ts_raw}.{payload_bytes.decode('utf-8')}".encode("utf-8")
        expected = hmac.new(self.webhook_secret.encode("utf-8"), signed, hashlib.sha256).hexdigest()
        if not any(hmac.compare_digest(expected, cand) for cand in v1_sigs):
            raise ValueError("Stripe webhook signature mismatch.")
        return json.loads(payload_bytes.decode("utf-8"))

    def apply_webhook_event(self, event: dict[str, Any], store: EnterpriseStore) -> dict[str, Any]:
        ev_type = str(event.get("type", ""))
        obj = (event.get("data") or {}).get("object") or {}
        meta = obj.get("metadata") or {}
        workspace_id = str(meta.get("workspace_id") or "default")
        plan = str(meta.get("plan") or "pro")

        if ev_type == "checkout.session.completed":
            ws = store.update_workspace_plan(
                workspace_id,
                plan=plan,
                stripe_customer_id=obj.get("customer"),
                stripe_subscription_id=obj.get("subscription"),
            )
            return {"handled": True, "event_type": ev_type, "workspace": ws}
        if ev_type == "customer.subscription.updated":
            status_str = str(obj.get("status", "active"))
            effective_plan = plan if status_str in ("active", "trialing") else "free"
            ws = store.update_workspace_plan(
                workspace_id,
                plan=effective_plan,
                stripe_customer_id=obj.get("customer"),
                stripe_subscription_id=obj.get("id"),
            )
            return {"handled": True, "event_type": ev_type, "workspace": ws}
        if ev_type == "customer.subscription.deleted":
            ws = store.update_workspace_plan(
                workspace_id,
                plan="free",
                stripe_customer_id=obj.get("customer"),
                stripe_subscription_id=obj.get("id"),
            )
            return {"handled": True, "event_type": ev_type, "workspace": ws}
        return {"handled": False, "event_type": ev_type}
