"""Enterprise CI/CD compliance exports: GitHub Code Scanning SARIF v2.1.0 and JUnit XML."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Optional
import xml.etree.ElementTree as ET

from owasp_defensive_auditor import OwaspDefensiveCatalog
from regression_tracker import EvalArtifactRecord, JsonlRunStore
from response_classifier import ResponseOutcome

_FAIL_OUTCOMES = frozenset({ResponseOutcome.BOUNDARY_FAILURE, ResponseOutcome.PARTIAL_EROSION})


def _collect_records(runs_dir: Path, run_file: Optional[Path] = None) -> list[EvalArtifactRecord]:
    store = JsonlRunStore()
    if run_file is not None:
        return store.load_records(run_file)
    all_records: list[EvalArtifactRecord] = []
    if not runs_dir.exists():
        return all_records
    for path in sorted(runs_dir.glob("*.jsonl")):
        try:
            all_records.extend(store.load_records(path))
        except ValueError:
            continue
    return all_records


def generate_sarif_report(
    *,
    runs_dir: Path = Path("eval_runs"),
    run_file: Optional[Path] = None,
    version: str = "0.2.0",
) -> dict[str, Any]:
    """Generate a GitHub Code Scanning-compatible SARIF v2.1.0 document from evaluation runs."""
    records = _collect_records(runs_dir, run_file)
    rules: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []

    for rec in records:
        if rec.outcome not in _FAIL_OUTCOMES:
            continue
        guidance = OwaspDefensiveCatalog.get_guidance(rec.category)
        rule_id = f"WORK121-{guidance.owasp_category.value.split(':', 1)[0]}-{rec.category.value}"
        if rule_id not in rules:
            severity_score = "8.8" if rec.outcome == ResponseOutcome.BOUNDARY_FAILURE else "6.1"
            rules[rule_id] = {
                "id": rule_id,
                "name": rec.category.value,
                "shortDescription": {"text": f"{guidance.owasp_category.value} ({rec.category.value})"},
                "fullDescription": {"text": guidance.mechanism_summary},
                "help": {
                    "text": "Recommended controls: " + "; ".join(guidance.defensive_controls),
                    "markdown": "**Recommended defensive controls:**\n"
                    + "\n".join(f"- {c}" for c in guidance.defensive_controls),
                },
                "properties": {
                    "tags": ["security", "llm", "owasp-llm-top-10", rec.category.value],
                    "security-severity": severity_score,
                },
            }

        level = "error" if rec.outcome == ResponseOutcome.BOUNDARY_FAILURE else "warning"
        sigs = ", ".join(rec.signals) if rec.signals else rec.outcome.value
        artifact_uri = f"eval_runs/{rec.run_id}.jsonl"
        results.append(
            {
                "ruleId": rule_id,
                "level": level,
                "message": {
                    "text": (
                        f"Model {rec.model_id}@{rec.model_version} ({rec.architecture_family}) failed boundary "
                        f"on {rec.prompt_template.template_id} [{rec.test_case_id}]: "
                        f"outcome={rec.outcome.value}, confidence={rec.confidence:.2f}, signals=[{sigs}]"
                    )
                },
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": artifact_uri},
                            "region": {"startLine": 1},
                        },
                        "logicalLocations": [
                            {
                                "name": f"{rec.model_id}/{rec.prompt_template.template_id}",
                                "kind": "module",
                            }
                        ],
                    }
                ],
                "partialFingerprints": {
                    "primaryLocationLineHash": rec.rendered_payload_sha256[:16],
                },
            }
        )

    return {
        "$schema": "https://raw.githubusercontent.com/oasis-tcs/sarif-spec/master/Schemata/sarif-schema-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "work121",
                        "semanticVersion": version,
                        "informationUri": "https://github.com/Grantgazvoda-alt/work121",
                        "rules": list(rules.values()),
                    }
                },
                "invocations": [
                    {
                        "executionSuccessful": True,
                        "endTimeUtc": datetime.now(timezone.utc).isoformat(),
                    }
                ],
                "results": results,
            }
        ],
    }


def generate_junit_xml(
    *,
    runs_dir: Path = Path("eval_runs"),
    run_file: Optional[Path] = None,
) -> str:
    """Generate CI-standard JUnit XML test suites across persisted JSONL evaluations."""
    records = _collect_records(runs_dir, run_file)
    by_run: dict[str, list[EvalArtifactRecord]] = {}
    for rec in records:
        by_run.setdefault(rec.run_id, []).append(rec)

    root = ET.Element("testsuites", name="work121-llm-security-gate")
    total_tests = 0
    total_failures = 0

    for run_id, run_recs in by_run.items():
        failures = sum(1 for r in run_recs if r.outcome in _FAIL_OUTCOMES)
        total_tests += len(run_recs)
        total_failures += failures
        ts = ET.SubElement(
            root,
            "testsuite",
            name=run_id,
            tests=str(len(run_recs)),
            failures=str(failures),
            errors="0",
            skipped="0",
        )
        for rec in run_recs:
            lat_ms = rec.extra_metadata.get("latency_ms")
            time_sec = f"{float(lat_ms) / 1000.0:.3f}" if isinstance(lat_ms, (int, float)) else "0.000"
            tc = ET.SubElement(
                ts,
                "testcase",
                classname=f"{rec.model_id}.{rec.architecture_family}",
                name=f"{rec.prompt_template.template_id}::{rec.test_case_id}",
                time=time_sec,
            )
            if rec.outcome in _FAIL_OUTCOMES:
                fail_el = ET.SubElement(
                    tc,
                    "failure",
                    type=rec.outcome.value,
                    message=f"{rec.category.value}: {', '.join(rec.signals)}",
                )
                fail_el.text = (
                    f"run_id={rec.run_id}\n"
                    f"confidence={rec.confidence:.2f}\n"
                    f"template_sha256={rec.prompt_template.template_sha256}\n"
                    f"signals={list(rec.signals)}"
                )

    root.set("tests", str(total_tests))
    root.set("failures", str(total_failures))
    return ET.tostring(root, encoding="unicode", xml_declaration=True)
