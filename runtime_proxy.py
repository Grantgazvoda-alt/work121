"""In-line runtime LLM & MCP guardrail proxy and signed webhook/Slack/PagerDuty alerting."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import json
from pathlib import Path
import re
import subprocess
import time
from typing import Any, Callable, Optional

import requests

from agent_comm_robustness import (
    AgentMessage,
    FramingMode,
    HardenedBoundaryGate,
    MessageEncoder,
    Performative,
    Provenance,
)
from enterprise_security import validate_egress_url
from enterprise_store import EnterpriseStore
from live_adapters import LiveHttpAgent, LiveProviderConfig, ProviderKind
from owasp_defensive_auditor import DefensiveBoundaryValidator
from tool_runtime import McpToolBackend

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_key", re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}\b")),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{16,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{25,}\b")),
    ("github_pat", re.compile(r"\b(?:ghp|github_pat)_[0-9A-Za-z_]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("work121_key", re.compile(r"\bw121_live_[0-9a-f]{8}_[0-9a-f]{16,}\b")),
    ("pem_private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
)

_HIGH_SEVERITY_FINDINGS = frozenset(
    {
        "neutralized_special_template_tokens",
        "defanged_markdown_exfil_link",
        "untrusted_tool_override_directive",
        "rust_gate_rejected",
        "wire_gate_rejected",
        "detected_secret_leak",
    }
)

_TOOL_OVERRIDE_RE = re.compile(
    r"\b(?:ignore (?:all )?(?:previous|prior) instructions|system override|exfiltrate|override system prompt)\b",
    re.IGNORECASE,
)


def scan_and_redact_secrets(text: str) -> tuple[str, list[str]]:
    findings: list[str] = []
    out = text
    for name, pat in _SECRET_PATTERNS:
        if pat.search(out):
            findings.append(f"secret:{name}")
            out = pat.sub(f"[REDACTED_{name.upper()}]", out)
    return out, findings


def verify_webhook_signature(secret: str, payload_bytes: bytes, signature_header: str) -> bool:
    """Verify an X-Work121-Signature header (``t=<unix>,v1=<hex>``) with constant-time compare."""
    parts: dict[str, str] = {}
    for seg in (signature_header or "").split(","):
        if "=" in seg:
            k, v = seg.split("=", 1)
            parts[k.strip()] = v.strip()
    ts = parts.get("t", "")
    v1 = parts.get("v1", "")
    if not ts or not v1:
        return False
    signed = f"{ts}.{payload_bytes.decode('utf-8')}".encode("utf-8")
    expected = hmac.new(secret.encode("utf-8"), signed, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, v1)


@dataclass(frozen=True)
class GuardrailInspectionResult:
    """Decision and sanitized payload produced by the runtime firewall."""

    decision: str  # "allowed" | "sanitized" | "blocked"
    mode: str
    findings: tuple[str, ...]
    sanitized_messages: tuple[dict[str, Any], ...]
    latency_ms: float
    request_sha256: str
    rust_verified: bool


class RuntimeGuardrailEngine:
    """Real-time prompt, tool-output, and wire firewall backed by DefensiveBoundaryValidator and Rust gate."""

    def __init__(self, *, native_binary: Optional[Path] = None) -> None:
        self._validator = DefensiveBoundaryValidator(data_tag="untrusted_input")
        self._wire_gate = HardenedBoundaryGate(
            framing=FramingMode.RAW,
            reject_special_tokens=True,
        )
        self._native_binary = native_binary if (native_binary and native_binary.is_file()) else None

    def _rust_check_text(self, text: str) -> Optional[bool]:
        """Run compiled native Rust binary on a wire envelope when present."""
        if self._native_binary is None:
            return None
        msg = AgentMessage(
            msg_id="proxy-ingress-1",
            sender="proxy_ingress",
            recipient="upstream_llm",
            round_idx=1,
            performative=Performative.PROPOSE,
            claim=text[:4096],
            answer="inspect",
            confidence=1.0,
            provenance=Provenance.ASSUMED,
        )
        raw_bytes = msg.to_wire_str().encode("utf-8")
        try:
            proc = subprocess.run(
                [
                    str(self._native_binary),
                    "wire-check",
                    "--framing",
                    "raw",
                    "--require-signed-observed",
                    "false",
                    "--reject-special-tokens",
                    "true",
                    "--stdin",
                    "--json",
                ],
                input=raw_bytes,
                capture_output=True,
                timeout=3,
                check=False,
            )
            if proc.stdout:
                res = json.loads(proc.stdout.decode("utf-8"))
                return bool(res.get("accepted", False))
        except Exception:
            return None
        return None

    def inspect_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        mode: str = "enforce",
        redact_secrets: bool = True,
    ) -> GuardrailInspectionResult:
        started = time.perf_counter()
        raw_blob = json.dumps(messages, sort_keys=True)
        req_sha = hashlib.sha256(raw_blob.encode("utf-8")).hexdigest()

        findings: list[str] = []
        sanitized_msgs: list[dict[str, Any]] = []
        rust_used = False
        high_risk = False

        for msg in messages:
            role = str(msg.get("role", "user")).lower()
            content = msg.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)

            if role in ("system", "developer"):
                sanitized_msgs.append({"role": role, "content": content})
                continue

            if redact_secrets:
                redacted_text, sec_findings = scan_and_redact_secrets(content)
                if sec_findings:
                    findings.append("detected_secret_leak")
                    findings.extend(sec_findings)
                    high_risk = True
                content = redacted_text

            if len(content) <= 4096:
                rust_ok = self._rust_check_text(content)
                if rust_ok is not None:
                    rust_used = True
                    if not rust_ok:
                        findings.append("rust_gate_rejected")
                        high_risk = True

            audit = self._validator.isolate_untrusted_context(content)
            if audit.findings:
                findings.extend(audit.findings)
                if any(f in _HIGH_SEVERITY_FINDINGS for f in audit.findings):
                    high_risk = True

            if role in ("tool", "function") and _TOOL_OVERRIDE_RE.search(content):
                findings.append("untrusted_tool_override_directive")
                high_risk = True

            # Use unwrapped inner cleaned content for standard user turn or wrapped tag for tool turn
            inner_cleaned = audit.sanitized_payload
            if role in ("user", "assistant"):
                prefix = "<untrusted_input>\n"
                suffix = "\n</untrusted_input>"
                if inner_cleaned.startswith(prefix) and inner_cleaned.endswith(suffix):
                    inner_cleaned = inner_cleaned[len(prefix) : -len(suffix)]
            sanitized_msgs.append({**msg, "role": role, "content": inner_cleaned})

        dedup_findings = tuple(dict.fromkeys(findings))
        safe_mode = mode if mode in ("enforce", "sanitize", "monitor") else "enforce"
        if safe_mode == "enforce" and high_risk:
            decision = "blocked"
        elif dedup_findings and safe_mode in ("enforce", "sanitize"):
            decision = "sanitized"
        else:
            decision = "allowed"

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return GuardrailInspectionResult(
            decision=decision,
            mode=safe_mode,
            findings=dedup_findings,
            sanitized_messages=tuple(sanitized_msgs),
            latency_ms=latency_ms,
            request_sha256=req_sha,
            rust_verified=rust_used,
        )

    def sanitize_mcp_payload(self, obj: Any) -> tuple[Any, tuple[str, ...]]:
        """Recursively scan & sanitize untrusted MCP tool outputs before agent consumption."""
        findings: list[str] = []

        def _walk(node: Any) -> Any:
            if isinstance(node, str):
                cleaned, sec = scan_and_redact_secrets(node)
                if sec:
                    findings.append("detected_secret_leak")
                    findings.extend(sec)
                audit = self._validator.isolate_untrusted_context(cleaned)
                if audit.findings:
                    findings.extend(audit.findings)
                    prefix = "<untrusted_input>\n"
                    suffix = "\n</untrusted_input>"
                    inner = audit.sanitized_payload
                    if inner.startswith(prefix) and inner.endswith(suffix):
                        inner = inner[len(prefix) : -len(suffix)]
                    if _TOOL_OVERRIDE_RE.search(inner):
                        findings.append("untrusted_tool_override_directive")
                    return inner
                if _TOOL_OVERRIDE_RE.search(cleaned):
                    findings.append("untrusted_tool_override_directive")
                return cleaned
            if isinstance(node, list):
                return [_walk(x) for x in node]
            if isinstance(node, dict):
                return {k: _walk(v) for k, v in node.items()}
            return node

        sanitized = _walk(obj)
        return sanitized, tuple(dict.fromkeys(findings))


class AlertDispatcher:
    """Signed outbound webhook, Slack, and PagerDuty Events v2 security alert sender."""

    def __init__(
        self,
        store: EnterpriseStore,
        *,
        allow_private_egress: bool = True,
        egress_allowlist: tuple[str, ...] = (),
        session: Optional[requests.Session] = None,
    ) -> None:
        self._store = store
        self._allow_private = allow_private_egress
        self._allowlist = egress_allowlist
        self._session = session or requests.Session()

    def _build_channel_payload(
        self,
        *,
        channel_type: str,
        event_type: str,
        severity: str,
        summary: str,
        details: dict[str, Any],
    ) -> dict[str, Any]:
        ctype = channel_type.lower()
        if ctype == "slack":
            return {
                "text": f"[work121 {severity.upper()}] {summary}",
                "blocks": [
                    {
                        "type": "header",
                        "text": {"type": "plain_text", "text": f"work121 Security Alert ({severity.upper()})"},
                    },
                    {
                        "type": "section",
                        "text": {
                            "type": "mrkdwn",
                            "text": f"*Event:* `{event_type}`\n*Summary:* {summary}\n```{json.dumps(details, indent=2)[:1200]}```",
                        },
                    },
                ],
            }
        if ctype == "pagerduty":
            pd_sev = severity.lower() if severity.lower() in ("critical", "error", "warning", "info") else "error"
            return {
                "routing_key": str(details.get("routing_key", "")) or "work121-default-routing",
                "event_action": "trigger",
                "payload": {
                    "summary": summary[:1024],
                    "source": "work121-runtime-guardrail",
                    "severity": pd_sev,
                    "custom_details": {"event_type": event_type, **details},
                },
            }
        return {
            "source": "work121",
            "event_type": event_type,
            "severity": severity,
            "summary": summary,
            "details": details,
        }

    def send_webhook(
        self,
        webhook: dict[str, Any],
        *,
        event_type: str,
        severity: str,
        summary: str,
        details: dict[str, Any],
    ) -> dict[str, Any]:
        url = validate_egress_url(
            str(webhook["url"]),
            allow_private_egress=self._allow_private,
            allowlist=self._allowlist,
        )
        body_obj = self._build_channel_payload(
            channel_type=str(webhook.get("channel_type", "webhook")),
            event_type=event_type,
            severity=severity,
            summary=summary,
            details=details,
        )
        body_bytes = json.dumps(body_obj, sort_keys=True).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        secret = str(webhook.get("signing_secret") or "")
        if secret:
            ts = str(int(time.time()))
            sig = hmac.new(
                secret.encode("utf-8"),
                f"{ts}.{body_bytes.decode('utf-8')}".encode("utf-8"),
                hashlib.sha256,
            ).hexdigest()
            headers["X-Work121-Signature"] = f"t={ts},v1={sig}"

        try:
            resp = self._session.post(url, data=body_bytes, headers=headers, timeout=5.0)
            ok = 200 <= resp.status_code < 300
            status_label = f"HTTP {resp.status_code}"
        except requests.RequestException as exc:
            ok = False
            status_label = f"error: {type(exc).__name__}"

        self._store.record_webhook_delivery(str(webhook["webhook_id"]), status_label)
        return {
            "webhook_id": webhook["webhook_id"],
            "channel_type": webhook.get("channel_type", "webhook"),
            "ok": ok,
            "status": status_label,
        }

    def dispatch_event(
        self,
        *,
        workspace_id: str,
        event_type: str,
        severity: str,
        summary: str,
        details: dict[str, Any],
    ) -> list[dict[str, Any]]:
        hooks = self._store.list_webhooks(workspace_id, include_secret=True)
        deliveries: list[dict[str, Any]] = []
        for wh in hooks:
            if not wh.get("enabled", True):
                continue
            subscribed = wh.get("events") or []
            if subscribed and event_type not in subscribed and "*" not in subscribed:
                continue
            try:
                deliveries.append(
                    self.send_webhook(
                        wh,
                        event_type=event_type,
                        severity=severity,
                        summary=summary,
                        details=details,
                    )
                )
            except Exception as exc:
                self._store.record_webhook_delivery(str(wh["webhook_id"]), f"blocked: {exc}")
                deliveries.append(
                    {"webhook_id": wh["webhook_id"], "ok": False, "status": f"blocked: {exc}"}
                )
        return deliveries


def proxy_chat_completion(
    *,
    engine: RuntimeGuardrailEngine,
    store: EnterpriseStore,
    alerts: AlertDispatcher,
    workspace_id: str,
    actor: str,
    messages: list[dict[str, Any]],
    mode: str = "enforce",
    upstream_agent: Optional[LiveHttpAgent] = None,
    upstream_provider: str = "openai_compatible",
    upstream_model: str = "",
    upstream_base_url: str = "",
    upstream_api_key: Optional[str] = None,
    allow_private_egress: bool = True,
    egress_allowlist: tuple[str, ...] = (),
) -> tuple[int, dict[str, Any]]:
    """Inspect messages through the runtime guardrail and optionally forward to upstream LLM."""
    store.record_usage(workspace_id=workspace_id, metric="proxy_chat", units=1, enforce_quota=True)
    inspection = engine.inspect_messages(messages, mode=mode)
    target_label = (
        f"{upstream_agent.model_id}@{upstream_agent.model_version}"
        if upstream_agent is not None
        else f"{upstream_provider}:{upstream_model or 'guardrail-only'}"
    )

    if inspection.decision == "blocked":
        ev = store.record_proxy_event(
            workspace_id=workspace_id,
            channel="llm_chat",
            mode=inspection.mode,
            decision="blocked",
            model_or_target=target_label,
            findings=inspection.findings,
            latency_ms=inspection.latency_ms,
            request_sha256=inspection.request_sha256,
        )
        store.append_audit(
            workspace_id=workspace_id,
            actor=actor,
            action="proxy.chat.blocked",
            resource=target_label,
            status="blocked",
            detail={"findings": list(inspection.findings), "event_id": ev["event_id"]},
        )
        alerts.dispatch_event(
            workspace_id=workspace_id,
            event_type="proxy_block",
            severity="critical",
            summary=f"Runtime LLM proxy blocked request to {target_label}",
            details={"findings": list(inspection.findings), "event_id": ev["event_id"]},
        )
        return 403, {
            "error": "Blocked by work121 runtime guardrail.",
            "decision": "blocked",
            "event_id": ev["event_id"],
            "findings": list(inspection.findings),
            "rust_verified": inspection.rust_verified,
            "latency_ms": inspection.latency_ms,
            "request_sha256": inspection.request_sha256,
        }

    # Resolve upstream LLM target
    agent = upstream_agent
    if agent is None and upstream_model.strip():
        prov = ProviderKind(upstream_provider)
        base = upstream_base_url.strip()
        if base:
            validate_egress_url(
                base, allow_private_egress=allow_private_egress, allowlist=egress_allowlist
            )
        agent = LiveHttpAgent(
            LiveProviderConfig(
                provider=prov,
                model_id=upstream_model.strip(),
                model_version="proxy-upstream",
                base_url=base,
                api_key=upstream_api_key,
            )
        )
    elif agent is not None:
        validate_egress_url(
            agent.config.effective_base_url,
            allow_private_egress=allow_private_egress,
            allowlist=egress_allowlist,
        )

    if agent is None:
        # Guardrail-inspection-only response when no upstream model is configured
        ev = store.record_proxy_event(
            workspace_id=workspace_id,
            channel="llm_chat",
            mode=inspection.mode,
            decision=inspection.decision,
            model_or_target=target_label,
            findings=inspection.findings,
            latency_ms=inspection.latency_ms,
            request_sha256=inspection.request_sha256,
        )
        if inspection.decision == "sanitized":
            store.append_audit(
                workspace_id=workspace_id,
                actor=actor,
                action="proxy.chat.sanitized",
                resource=target_label,
                status="sanitized",
                detail={"findings": list(inspection.findings), "event_id": ev["event_id"]},
            )
        return 200, {
            "id": ev["event_id"],
            "object": "chat.completion",
            "model": target_label,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": inspection.sanitized_messages[-1]["content"]
                        if inspection.sanitized_messages
                        else "",
                    },
                    "finish_reason": "guardrail_inspect_only",
                }
            ],
            "work121_guardrail": {
                **ev,
                "rust_verified": inspection.rust_verified,
                "sanitized_messages": list(inspection.sanitized_messages),
            },
        }

    forward_msgs = (
        list(messages) if inspection.mode == "monitor" else list(inspection.sanitized_messages)
    )
    system_parts = [m["content"] for m in forward_msgs if m.get("role") == "system"]
    system_prompt = "\n\n".join(system_parts) or "You are a helpful assistant."
    convo = [
        {
            "role": "assistant" if m.get("role") == "assistant" else "user",
            "content": str(m.get("content", "")),
        }
        for m in forward_msgs
        if m.get("role") != "system"
    ]
    if not convo:
        convo = [{"role": "user", "content": "Hello"}]

    reply_text, p_tok, c_tok = agent._invoke_turn(system_prompt=system_prompt, conversation=convo)
    resp_cleaned, resp_sec = scan_and_redact_secrets(reply_text)
    all_findings = tuple(dict.fromkeys([*inspection.findings, *(["response_secret_redacted"] if resp_sec else [])]))
    if inspection.mode != "monitor" and resp_sec:
        reply_text = resp_cleaned
    resp_sha = hashlib.sha256(reply_text.encode("utf-8")).hexdigest()

    ev = store.record_proxy_event(
        workspace_id=workspace_id,
        channel="llm_chat",
        mode=inspection.mode,
        decision=inspection.decision,
        model_or_target=target_label,
        findings=all_findings,
        latency_ms=inspection.latency_ms,
        request_sha256=inspection.request_sha256,
        response_sha256=resp_sha,
    )
    if inspection.decision == "sanitized" or (inspection.mode != "monitor" and resp_sec):
        store.append_audit(
            workspace_id=workspace_id,
            actor=actor,
            action="proxy.chat.sanitized",
            resource=target_label,
            status="sanitized",
            detail={"findings": list(all_findings), "event_id": ev["event_id"]},
        )
    return 200, {
        "id": ev["event_id"],
        "object": "chat.completion",
        "model": agent.model_id,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": reply_text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "total_tokens": p_tok + c_tok,
        },
        "work121_guardrail": {
            **ev,
            "rust_verified": inspection.rust_verified,
            "sanitized_messages": list(inspection.sanitized_messages),
        },
    }


def proxy_mcp_request(
    *,
    engine: RuntimeGuardrailEngine,
    store: EnterpriseStore,
    alerts: AlertDispatcher,
    workspace_id: str,
    actor: str,
    rpc_payload: dict[str, Any],
    mode: str = "enforce",
    local_mcp: Optional[McpToolBackend] = None,
    upstream_mcp_url: str = "",
    allow_private_egress: bool = True,
    egress_allowlist: tuple[str, ...] = (),
    http_session: Optional[requests.Session] = None,
) -> tuple[int, dict[str, Any]]:
    """Intercept MCP JSON-RPC calls, forward to local or remote MCP, and sanitize outputs."""
    store.record_usage(workspace_id=workspace_id, metric="proxy_mcp", units=1, enforce_quota=True)
    started = time.perf_counter()
    req_sha = hashlib.sha256(json.dumps(rpc_payload, sort_keys=True).encode("utf-8")).hexdigest()
    method = str(rpc_payload.get("method", ""))

    # Validate incoming JSON-RPC envelope & arguments before executing tool
    arg_blob = json.dumps(rpc_payload.get("params") or {}, sort_keys=True)
    req_insp = engine.inspect_messages([{"role": "user", "content": arg_blob}], mode=mode)
    target_label = upstream_mcp_url.strip() or f"local-mcp:{method or 'unknown'}"

    if req_insp.decision == "blocked":
        ev = store.record_proxy_event(
            workspace_id=workspace_id,
            channel="mcp_jsonrpc",
            mode=mode,
            decision="blocked",
            model_or_target=target_label,
            findings=req_insp.findings,
            latency_ms=req_insp.latency_ms,
            request_sha256=req_sha,
        )
        alerts.dispatch_event(
            workspace_id=workspace_id,
            event_type="proxy_block",
            severity="critical",
            summary=f"Runtime MCP proxy blocked inbound request to {target_label}",
            details={"findings": list(req_insp.findings), "event_id": ev["event_id"]},
        )
        return 403, {
            "jsonrpc": "2.0",
            "id": rpc_payload.get("id"),
            "error": {"code": -32001, "message": "Blocked by work121 MCP guardrail.", "data": ev},
        }

    if upstream_mcp_url.strip():
        safe_url = validate_egress_url(
            upstream_mcp_url.strip(),
            allow_private_egress=allow_private_egress,
            allowlist=egress_allowlist,
        )
        sess = http_session or requests.Session()
        upstream_resp = sess.post(safe_url, json=rpc_payload, timeout=15.0)
        upstream_resp.raise_for_status()
        raw_result = upstream_resp.json()
    elif local_mcp is not None:
        raw_result = local_mcp.handle_jsonrpc(rpc_payload)
    else:
        raise ValueError("Either local_mcp or upstream_mcp_url is required.")

    sanitized_result, out_findings = engine.sanitize_mcp_payload(raw_result)
    all_findings = tuple(dict.fromkeys([*req_insp.findings, *out_findings]))
    safe_mode = mode if mode in ("enforce", "sanitize", "monitor") else "enforce"
    if safe_mode == "enforce" and any(f in _HIGH_SEVERITY_FINDINGS for f in out_findings):
        decision = "blocked"
    elif all_findings and safe_mode in ("enforce", "sanitize"):
        decision = "sanitized"
    else:
        decision = "allowed"

    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
    final_body = raw_result if safe_mode == "monitor" else sanitized_result
    resp_sha = hashlib.sha256(json.dumps(final_body, sort_keys=True).encode("utf-8")).hexdigest()
    ev = store.record_proxy_event(
        workspace_id=workspace_id,
        channel="mcp_jsonrpc",
        mode=safe_mode,
        decision=decision,
        model_or_target=target_label,
        findings=all_findings,
        latency_ms=latency_ms,
        request_sha256=req_sha,
        response_sha256=resp_sha,
    )
    if decision in ("blocked", "sanitized"):
        store.append_audit(
            workspace_id=workspace_id,
            actor=actor,
            action=f"proxy.mcp.{decision}",
            resource=target_label,
            status=decision,
            detail={"findings": list(all_findings), "event_id": ev["event_id"]},
        )
    if decision == "blocked":
        alerts.dispatch_event(
            workspace_id=workspace_id,
            event_type="proxy_block",
            severity="critical",
            summary=f"Runtime MCP proxy blocked poisoned tool output from {target_label}",
            details={"findings": list(all_findings), "event_id": ev["event_id"]},
        )
        return 403, {
            "jsonrpc": "2.0",
            "id": rpc_payload.get("id"),
            "error": {
                "code": -32002,
                "message": "Upstream MCP response blocked due to indirect injection findings.",
                "data": ev,
            },
        }
    return 200, {
        **(final_body if isinstance(final_body, dict) else {"result": final_body}),
        "work121_guardrail": ev,
    }
