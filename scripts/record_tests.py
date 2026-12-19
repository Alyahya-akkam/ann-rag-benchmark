#!/usr/bin/env python3
"""Run the automated test suite and record its outcome -> results/test_summary.json.

Runs `<this python> -m pytest -q -rs -p no:cacheprovider --junitxml=<tmp>` from the
project root and records the passed / failed / skipped / error counts (from the JUnit XML
report), the number of tests per file, the skip reasons, the timestamp, the duration and
the command. The suite includes tests that need the embedded data in data/ and a CUDA GPU
(tests/test_data_pipeline.py); on a machine without them those are skipped, which the
skipped count shows. Exit status: that of pytest.
Usage: .venv/bin/python scripts/record_tests.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "test_summary.json"


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        xml = Path(tmp) / "junit.xml"
        cmd = [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", f"--junitxml={xml}"]
        started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        secs = time.perf_counter() - t0
        tree = ET.parse(xml)
    counts = Counter()
    per_file = Counter()
    skip_reasons = Counter()
    for tc in tree.iter("testcase"):
        cls = tc.get("classname", "")
        per_file[cls.replace(".", "/") + ".py"] += 1
        if tc.find("failure") is not None:
            counts["failed"] += 1
        elif tc.find("error") is not None:
            counts["errors"] += 1
        elif tc.find("skipped") is not None:
            counts["skipped"] += 1
            skip_reasons[tc.find("skipped").get("message", "")] += 1
        else:
            counts["passed"] += 1
    summary = {
        "timestamp_utc": started,
        "command": "python -m pytest -q (run as: " + " ".join(
            [Path(cmd[0]).relative_to(ROOT).as_posix() if Path(cmd[0]).is_relative_to(ROOT) else cmd[0]]
            + cmd[1:-1]) + ", plus --junitxml to a temporary file)",
        "cwd": ".",
        "exit_status": proc.returncode,
        "duration_seconds": round(secs, 1),
        "collected": sum(per_file.values()),
        "passed": counts["passed"],
        "failed": counts["failed"],
        "errors": counts["errors"],
        "skipped": counts["skipped"],
        "skip_reasons": dict(skip_reasons),
        "tests_per_file": dict(sorted(per_file.items())),
        "pytest_summary_line": proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "",
    }
    OUT.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    print(json.dumps(summary, indent=2))
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
