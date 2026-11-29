#!/usr/bin/env python3
"""Run Data Science (dsx) invariant mutants against disposable copies."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTEST = (".venv/bin/pytest", "-p", "no:cacheprovider", "-q")


@dataclass(frozen=True)
class Mutation:
    target_file: str
    original: str
    replacement: str
    test_file: str
    must_fail_test: str

    def command(self, repo: Path) -> list[str]:
        return [str(repo / PYTEST[0]), *PYTEST[1:], f"{self.test_file}::{self.must_fail_test}"]

    def named_failure(self, output: str) -> bool:
        if re.search(r"\b(?:SyntaxError|ImportError|ModuleNotFoundError)\b", output):
            return False
        pattern = (
            rf"^FAILED\s+{re.escape(self.test_file)}::{re.escape(self.must_fail_test)}(?=\[|\s|$)"
        )
        return bool(re.search(pattern, output, re.MULTILINE))


MUTATIONS = {
    "import_boundary_core_isolation": Mutation(
        "src/dsx/quality/imports.py",
        "if _top_level(alias.name) in forbidden:",
        "if False:",
        "tests/test_import_boundary.py",
        "test_plain_import_violation_is_detected",
    ),
    "supported_task_explicit_refusal": Mutation(
        "src/dsx/task.py",
        "if (task.target_kind, task.outcome_timing) not in SUPPORTED:",
        "if False:",
        "tests/test_task_and_policy.py",
        "test_unsupported_task_is_refused_explicitly",
    ),
    "outcome_temporal_granularity": Mutation(
        "src/dsx/outcome.py",
        (
            "if definition.comparison is ComparisonMode.DIRECT "
            "and left.temporal is not right.temporal:"
        ),
        "if False:",
        "tests/test_outcome.py",
        "test_direct_comparison_of_date_and_instant_is_refused",
    ),
    "window_provenance_no_future_labels": Mutation(
        "src/dsx/samples.py",
        "elif fit.labels_known_until >= target.start_epoch:",
        "elif False:",
        "tests/test_window_provenance.py",
        "test_future_labels_without_shared_rows_are_refused",
    ),
    "protocol_preflight_clean_role_guard": Mutation(
        "protocol/preflight.py",
        "if CLEAN_ROLE not in control:",
        "if False:",
        "tests/test_case_protocol.py",
        "test_a_control_without_a_clean_role_is_refused",
    ),
    "protocol_preflight_challenger_guard": Mutation(
        "protocol/preflight.py",
        'return ["блока `challenger` нет — объявите претендента или `none: <причина>`"]',
        "return []",
        "tests/test_case_protocol.py",
        "test_the_builder_is_not_called_without_a_challenger_declaration",
    ),
}


def run_mutation(repo: Path, identity: str, mutation: Mutation, timeout: int) -> dict:
    started = time.monotonic()
    result = {
        "id": identity,
        "target_file": mutation.target_file,
        "must_fail_test": mutation.must_fail_test,
        "killed": False,
        "test_exit_code": None,
        "duration_s": 0.0,
        "error": None,
    }
    ignore = shutil.ignore_patterns(".git", ".venv", "__pycache__", ".pytest_cache")
    try:
        with tempfile.TemporaryDirectory(prefix="dsx-mutant-") as temporary:
            copy = Path(temporary)
            for name in ("src", "protocol", "tests"):
                shutil.copytree(repo / name, copy / name, ignore=ignore)
            shutil.copy2(repo / "pyproject.toml", copy)

            target = copy / mutation.target_file
            contents = target.read_text(encoding="utf-8")
            occurrences = contents.count(mutation.original)
            if occurrences != 1:
                result["error"] = f"Expected one mutation site, found {occurrences}"
            else:
                target.write_text(
                    contents.replace(mutation.original, mutation.replacement, 1),
                    encoding="utf-8",
                )
                env = os.environ | {
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "PYTHONPATH": f"{copy / 'src'}{os.pathsep}{copy}",
                }
                completed = subprocess.run(
                    mutation.command(repo),
                    cwd=copy,
                    env=env,
                    timeout=timeout,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                )
                result["test_exit_code"] = completed.returncode
                result["killed"] = completed.returncode > 0 and mutation.named_failure(
                    completed.stdout
                )
                if not result["killed"]:
                    result["error"] = completed.stdout.strip()[-1500:]
    except (OSError, subprocess.TimeoutExpired) as error:
        result["error"] = str(error)
    result["duration_s"] = round(time.monotonic() - started, 3)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", action="append", choices=sorted(MUTATIONS))
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    selected = args.only if args.only else list(MUTATIONS)
    results = [
        run_mutation(ROOT, identity, MUTATIONS[identity], args.timeout) for identity in selected
    ]
    ok = all(item["killed"] for item in results)
    payload = {"ok": ok, "results": results}

    if args.json:
        print(json.dumps(payload, ensure_ascii=False))
    else:
        for item in results:
            status = "KILLED" if item["killed"] else "SURVIVED"
            print(f"{status} {item['id']} ({item['duration_s']}s)")
            if not item["killed"] and item["error"]:
                print(item["error"])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
