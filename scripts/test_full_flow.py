#!/usr/bin/env python3
"""End-to-end smoke test for SafeSpeech live Hindi moderation flow."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib import error, request


@dataclass
class RunResult:
    ok: bool
    summary: dict[str, Any]
    errors: list[str]


def _http_get(url: str, timeout: float = 30.0) -> tuple[int, Any]:
    req = request.Request(url=url, method="GET")
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, json.loads(body)
    except error.HTTPError as exc:
        return exc.code, {"detail": exc.read().decode("utf-8")}
    except error.URLError as exc:
        return 0, {"detail": str(exc)}


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 120.0) -> tuple[int, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = request.Request(
        url=url,
        method="POST",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            out = resp.read().decode("utf-8")
            return resp.status, json.loads(out)
    except error.HTTPError as exc:
        return exc.code, {"detail": exc.read().decode("utf-8")}
    except error.URLError as exc:
        return 0, {"detail": str(exc)}


def _wait_for_health(base_url: str, timeout_s: int = 120) -> bool:
    deadline = time.time() + timeout_s
    health_url = f"{base_url}/health"
    while time.time() < deadline:
        try:
            status, payload = _http_get(health_url, timeout=3.0)
            if status == 200 and payload.get("status") == "ok":
                return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


def _run_flow(base_url: str) -> RunResult:
    errors: list[str] = []

    status, metrics_before = _http_get(f"{base_url}/metrics")
    if status != 200:
        errors.append(f"/metrics failed before requests: status={status} payload={metrics_before}")
        metrics_before = {}

    non_hate_text = "यह पाठ घृणित नहीं है"
    hate_text = "यह आदमी बहुत घटिया और नफरत फैलाने वाला है"

    status_non_hate, non_hate_resp = _http_post_json(
        f"{base_url}/v1/moderate-hindi",
        {"text": non_hate_text},
        timeout=120.0,
    )
    if status_non_hate != 200:
        errors.append(
            f"non-hate request failed: status={status_non_hate} payload={non_hate_resp}"
        )
    else:
        if non_hate_resp.get("is_hate") is not False:
            errors.append("non-hate request expected is_hate=false")
        if non_hate_resp.get("output_text") != non_hate_text:
            errors.append("non-hate request expected unchanged output_text")

    status_hate, hate_resp = _http_post_json(
        f"{base_url}/v1/moderate-hindi",
        {"text": hate_text},
        timeout=180.0,
    )
    if status_hate != 200:
        errors.append(f"hate request failed: status={status_hate} payload={hate_resp}")
    else:
        if hate_resp.get("is_hate") is not True:
            errors.append("hate request expected is_hate=true")
        influential_words = hate_resp.get("influential_words") or []
        if not isinstance(influential_words, list):
            errors.append("hate request influential_words should be a list")
        mitigation = hate_resp.get("mitigation")
        if mitigation is None:
            errors.append("hate request expected mitigation payload")

    status, metrics_after = _http_get(f"{base_url}/metrics")
    if status != 200:
        errors.append(f"/metrics failed after requests: status={status} payload={metrics_after}")
        metrics_after = {}
    else:
        before_count = int(metrics_before.get("request_count", 0))
        after_count = int(metrics_after.get("request_count", 0))
        if after_count - before_count < 2:
            errors.append(
                "metrics request_count did not increase by at least 2 after flow requests"
            )

    summary = {
        "base_url": base_url,
        "non_hate_status": status_non_hate,
        "hate_status": status_hate,
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
        "non_hate_response": non_hate_resp,
        "hate_response": hate_resp,
    }
    return RunResult(ok=not errors, summary=summary, errors=errors)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run SafeSpeech full live API flow smoke test")
    parser.add_argument("--base-url", default="http://localhost:8000", help="API base URL")
    parser.add_argument(
        "--start-server",
        action="store_true",
        help="Start local API server with run_api.py before testing",
    )
    parser.add_argument("--classifier-path", type=Path, help="Classifier checkpoint path")
    parser.add_argument("--mlm-path", type=Path, help="MLM checkpoint path")
    parser.add_argument("--device", default="cpu", help="Inference device for local startup")
    parser.add_argument("--startup-timeout", type=int, default=120, help="Seconds to wait for /health")
    args = parser.parse_args()

    proc: subprocess.Popen[str] | None = None
    try:
        if args.start_server:
            if args.classifier_path is None or args.mlm_path is None:
                print(
                    "--classifier-path and --mlm-path are required with --start-server",
                    file=sys.stderr,
                )
                return 2

            cmd = [
                sys.executable,
                "scripts/run_api.py",
                "--classifier-path",
                str(args.classifier_path),
                "--mlm-path",
                str(args.mlm_path),
                "--device",
                args.device,
                "--port",
                args.base_url.rsplit(":", maxsplit=1)[-1],
            ]
            proc = subprocess.Popen(cmd)
            if not _wait_for_health(args.base_url, timeout_s=args.startup_timeout):
                print("Server did not become healthy in time", file=sys.stderr)
                return 2

        if not args.start_server:
            ok = _wait_for_health(args.base_url, timeout_s=5)
            if not ok:
                print(
                    (
                        f"API is not reachable at {args.base_url}. "
                        "Start the server first, or rerun with --start-server."
                    ),
                    file=sys.stderr,
                )
                return 2

        result = _run_flow(args.base_url)
        print(json.dumps(result.summary, ensure_ascii=False, indent=2))

        if result.ok:
            print("\nPASS: SafeSpeech live flow checks succeeded.")
            return 0

        print("\nFAIL: SafeSpeech live flow checks failed:", file=sys.stderr)
        for err in result.errors:
            print(f"- {err}", file=sys.stderr)
        return 1
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
