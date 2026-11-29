#!/usr/bin/env python3
"""Run the Dark Factory checks selected by the Data Science project adapter."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADAPTER_TIMEOUT = 60
GIT_DIFF_FLAGS = ("--binary", "--no-renames", "--ignore-submodules=none", "--no-ext-diff")
GIT_SNAPSHOT_CONFIG = (
    "-c",
    "core.ignoreStat=false",
    "-c",
    "core.fsmonitor=false",
    "-c",
    "core.splitIndex=false",
)
PLAN_FIELDS = (
    "auto_accept_allowed",
    "changed_files",
    "uncovered_files",
    "barriers",
    "rehearsal_required",
    "required_artifacts",
    "resources",
    "requires_owner_authorization",
)


class GateError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise GateError(64, message)


def adapter_tools(env: dict[str, str]) -> list[str]:
    binary = (
        env.get("HERDR_ADAPTER_BIN")
        or shutil.which("herdr-adapter", path=env.get("PATH"))
        or str(Path.home() / ".local/bin/herdr-adapter")
    )
    if not binary or not Path(binary).is_file():
        raise GateError(69, "herdr-adapter not found; set HERDR_ADAPTER_BIN")

    override = env.get("HERDR_ADAPTER_PYTHON")
    candidates = (
        [override]
        if override
        else [
            sys.executable,
            "python3.14",
            "python3.13",
            "python3",
            "/opt/homebrew/bin/python3.14",
            "/opt/homebrew/bin/python3.13",
        ]
    )
    for name in candidates:
        python = name if Path(name).is_file() else shutil.which(name, path=env.get("PATH"))
        if python is None:
            continue
        try:
            probe = subprocess.run(
                [python, "-c", "import sys; raise SystemExit(sys.version_info < (3, 13))"],
                env=env,
                capture_output=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if probe.returncode == 0:
            return [str(Path(python).absolute()), str(Path(binary).resolve())]
    raise GateError(69, "Python 3.13+ not found for herdr-adapter; check HERDR_ADAPTER_PYTHON")


def adapter_call(
    command: list[str], env: dict[str, str], *, phase: str, data: bytes | None = None
) -> dict:
    try:
        result = subprocess.run(
            command,
            env=env,
            input=data,
            capture_output=True,
            timeout=ADAPTER_TIMEOUT,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise GateError(69, f"herdr-adapter {phase}: {error}") from error

    try:
        payload = json.loads(result.stdout)
    except (ValueError, UnicodeError):
        payload = None
    if result.returncode:
        code = 69 if result.returncode == 69 else 65
        detail = (
            json.dumps(payload, ensure_ascii=False)
            if isinstance(payload, dict)
            else (result.stdout + result.stderr).decode("utf-8", errors="replace").strip()[-2500:]
        )
        raise GateError(code, f"herdr-adapter {phase} failed ({result.returncode}): {detail}")
    if not isinstance(payload, dict) or payload.get("ok") is not True:
        raise GateError(69, f"Invalid JSON result from herdr-adapter {phase}")
    return payload


@dataclass(frozen=True)
class GitSnapshot:
    revs: tuple[bytes, ...]
    head: bytes | None
    names: bytes
    diff: bytes

    def plan_input(self) -> bytes:
        names = self.names.decode("utf-8").removesuffix("\x00")
        if "\r" in names or "\n" in names:
            raise GateError(64, "Git path contains a line break")
        return self.names.removesuffix(b"\x00").replace(b"\x00", b"\n")


class RepositoryGit:
    def __init__(self, repo: Path, env: dict[str, str]) -> None:
        git = shutil.which("git", path=env.get("PATH"))
        if git is None:
            raise GateError(69, "git not found")
        self.command = [git, "-C", str(repo)]
        self.env = {key: value for key, value in env.items() if not key.startswith("GIT_")}
        self.env.update(
            GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_OPTIONAL_LOCKS="0"
        )
        root_error = "Directory is not the root of a Git repository or worktree"
        if not (repo / ".git").exists():
            raise GateError(69, root_error)
        root = self.read("rev-parse", "--show-toplevel").decode("utf-8").removesuffix("\n")
        if Path(root).resolve() != repo:
            raise GateError(69, root_error)

    def read(self, *args: str, index: Path | None = None, data: bytes | None = None) -> bytes:
        env = self.env if index is None else self.env | {"GIT_INDEX_FILE": str(index)}
        try:
            result = subprocess.run(
                [*self.command, *args],
                env=env,
                input=data,
                capture_output=True,
                timeout=ADAPTER_TIMEOUT,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise GateError(69, f"git {args[0]}: {error}") from error
        if result.returncode:
            detail = result.stderr.decode("utf-8", errors="replace").strip()[-2000:]
            raise GateError(69, f"git {args[0]} failed ({result.returncode}): {detail}")
        return result.stdout

    def diff(self, index: Path, *args: str) -> bytes:
        return self.read(
            "-c",
            "core.quotepath=false",
            *GIT_SNAPSHOT_CONFIG,
            "diff",
            *GIT_DIFF_FLAGS,
            *args,
            index=index,
        )

    def snapshot(self, revision: str, *, before: GitSnapshot | None = None) -> GitSnapshot:
        entries = self.read("ls-files", "-v", "-z").split(b"\x00")
        if any(entry and not entry.startswith(b"H ") for entry in entries):
            raise GateError(
                65,
                "Git index contains a non-H entry (assume-unchanged, skip-worktree, or unmerged)",
            )

        changed = "Repository snapshot changed during verification"
        revs = tuple(self.read("rev-parse", "--revs-only", revision).splitlines())
        if before is not None and revs != before.revs:
            raise GateError(65, changed)
        if not revs:
            raise GateError(69, f"No Git revisions found for {revision!r}")
        if len(revs) not in (1, 2, 3):
            raise GateError(
                65, f"Unsupported number of Git revisions for {revision!r}: {len(revs)}"
            )

        stage_entries = self.read("ls-files", "-s", "-z")
        with tempfile.TemporaryDirectory(prefix="herdr-git-idx-") as directory:
            index = Path(directory) / "index"
            if stage_entries:
                self.read(
                    *GIT_SNAPSHOT_CONFIG,
                    "update-index",
                    "-z",
                    "--index-info",
                    index=index,
                    data=stage_entries,
                )

            head = None
            if len(revs) in (2, 3):
                right = revs[0].decode("ascii")
                head = self.read("rev-parse", "--verify", "HEAD").strip()
                if (
                    (before is not None and head != before.head)
                    or self.read("rev-parse", "--verify", f"{right}^{{commit}}").strip() != head
                    or self.diff(index, "HEAD", "--")
                    or self.diff(index, "--cached", "HEAD", "--")
                ):
                    msg = (
                        changed
                        if before is not None
                        else "Working tree and index must match HEAD and the right edge"
                    )
                    raise GateError(65, msg)

            names = self.diff(index, "--name-only", "-z", revision, "--")
            snapshot = GitSnapshot(revs, head, names, self.diff(index, revision, "--"))
        if before is not None and snapshot != before:
            raise GateError(65, changed)
        return snapshot


def run_step(
    command: list[str],
    kind: str,
    identity: str,
    *,
    repo: Path,
    env: dict[str, str],
    deadline: float,
    steps: list[dict],
) -> bool:
    started = time.monotonic()
    output = ""
    code = 124
    timed_out = started >= deadline
    try:
        if not timed_out:
            with subprocess.Popen(
                command,
                cwd=repo,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding="utf-8",
                errors="replace",
                start_new_session=True,
            ) as process:
                try:
                    output, _ = process.communicate(timeout=max(0, deadline - time.monotonic()))
                    code = process.returncode
                except subprocess.TimeoutExpired:
                    timed_out = True
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    output, _ = process.communicate()
    except OSError as error:
        raise GateError(69, f"Cannot execute {command[0]}: {error}") from error
    if timed_out:
        output += "\nGate timeout exceeded"
    steps.append(
        {
            "kind": kind,
            "id": identity,
            "command": command,
            "returncode": code,
            "ok": code == 0,
            "duration_ms": round((time.monotonic() - started) * 1000),
            "output_tail": output.strip()[-2500:],
        }
    )
    if timed_out:
        raise GateError(1, f"Gate timeout at {kind} {identity}")
    return code == 0


def run_checks(plan: dict, report: dict, env: dict[str, str], timeout: int) -> None:
    steps = report["steps"]
    deadline = time.monotonic() + timeout
    results: dict[tuple[str, ...], bool] = {}

    def check(kind: str, identity: str, command: list[str]) -> None:
        key = tuple(command)
        if key not in results:
            results[key] = run_step(
                command,
                kind,
                identity,
                repo=ROOT,
                env=env,
                deadline=deadline,
                steps=steps,
            )

    for invariant in plan["invariants"]:
        check("invariant", invariant["id"], invariant["test_command"])
    for invariant in plan["invariants"]:
        check("mutant", invariant["id"], invariant["mutant"]["command"])

    for surface in plan["surfaces"]:
        for command in surface["checks"]:
            check("surface", surface["id"], command)

    if not all(results.values()):
        raise GateError(1, "One or more local checks failed")


def verify(args: argparse.Namespace, report: dict) -> None:
    repo = ROOT.resolve()
    if args.git_diff is not None and (not args.git_diff or args.git_diff.startswith("-")):
        raise GateError(64, "Invalid Git diff range")
    env = os.environ | {"PYTHONDONTWRITEBYTECODE": "1"}
    tools = adapter_tools(env)
    git = RepositoryGit(repo, env) if args.git_diff is not None else None
    before = git.snapshot(args.git_diff) if git is not None else None
    source = ["--files-from", "-"] if before is not None else ["--files", *args.files]
    data = before.plan_input() if before is not None else None

    common = ["--repo", str(repo), "--json"]
    adapter_call([*tools, "validate", *common, "--check-paths"], env, phase="validate")
    plan = adapter_call([*tools, "plan", *common, *source], env, phase="plan", data=data)
    if plan["gate"] is None:
        raise GateError(65, "Adapter has no [gate] timeout")
    report.update((key, plan[key]) for key in PLAN_FIELDS)
    report["invariants"] = [
        {"id": row["id"], "untouched_locations": row["untouched_locations"]}
        for row in plan["invariants"]
    ]
    report["surfaces"] = [row["id"] for row in plan["surfaces"]]

    check_error = None
    try:
        with tempfile.TemporaryDirectory(prefix="herdr-verify-") as temporary:
            run_checks(plan, report, env | {"TMPDIR": temporary}, plan["gate"]["timeout_seconds"])
    except GateError as error:
        if before is None or error.code != 1:
            raise
        check_error = error

    if git is not None and before is not None:
        git.snapshot(args.git_diff, before=before)
        report["diff_sha256"] = hashlib.sha256(before.diff).hexdigest()
    if check_error is not None:
        raise check_error


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    parser = Parser(description=__doc__, allow_abbrev=False)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--files", nargs="+")
    source.add_argument("--git-diff")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--report-file", type=Path)

    args = argparse.Namespace(report_file=None)
    report = {
        "ok": False,
        "exit_code": 0,
        "auto_accept_allowed": False,
        "changed_files": [],
        "diff_sha256": None,
        "invariants": [],
        "surfaces": [],
        "uncovered_files": [],
        "barriers": [],
        "rehearsal_required": False,
        "required_artifacts": [],
        "resources": [],
        "requires_owner_authorization": False,
        "steps": [],
    }
    try:
        parser.parse_args(argv, namespace=args)
        verify(args, report)
        report["ok"] = True
    except GateError as error:
        report.update(exit_code=error.code, error=str(error))
    except (OSError, KeyError, TypeError, ValueError) as error:
        report.update(exit_code=69, error=str(error))

    if args.report_file is not None:
        try:
            args.report_file.write_text(
                json.dumps(report, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        except OSError as error:
            report.update(ok=False, exit_code=69, error=f"Cannot write report: {error}")
    if "--json" in argv:
        print(json.dumps(report, ensure_ascii=False))
    else:
        for step in report["steps"]:
            label = "OK" if step["ok"] else "FAIL"
            print(f"{label} {step['kind']} {step['id']}")
            if not step["ok"]:
                print(step["output_tail"])
        print(
            "Gate passed" if report["ok"] else report["error"],
            file=sys.stdout if report["ok"] else sys.stderr,
        )
    return report["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
