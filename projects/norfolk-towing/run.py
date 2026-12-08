"""Прогон двадцать первого кейса через `protocol.preflight.guarded`."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from dsx.project import load
from dsx.runner import RESERVE, objects_across_splits, run

PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from protocol.preflight import guarded, save_control_run  # noqa: E402

PREREG = ROOT / "docs" / "prereg-case-21.md"

_spec = importlib.util.spec_from_file_location("build", PROJECT / "build.py")
_build = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_build)


def _execute():
    form = load(PROJECT / "project.yaml")
    result = run(form, _build.build(), PROJECT / "report")
    saved = save_control_run(PROJECT, PREREG, [s.finding for s in result.checks.signals])
    if saved is not None:
        print(f"доказательство контрольного прогона записано: {saved}")
    return result


def main() -> int:
    result = guarded(PROJECT, PREREG, _execute)
    print(result.summary())
    print("индексов по обе стороны:", len(objects_across_splits(result)) or "нет")
    print("резерв не израсходован:", result.samples.extent(RESERVE))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
