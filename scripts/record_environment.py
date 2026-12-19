#!/usr/bin/env python3
"""Record the machine and software environment of the runs -> results/environment.json.

Records
  * cpu_model            "model name" of /proc/cpuinfo
  * cpu_cores, cpu_threads  physical cores (unique (physical id, core id)) and logical CPUs
  * l3_cache_bytes       /sys/devices/system/cpu/cpu0/cache/index3/size (fallback: lscpu)
  * mem_total_gib        MemTotal of /proc/meminfo in GiB (2^30 bytes)
  * os, kernel           PRETTY_NAME of /etc/os-release, platform.release()
  * python, versions     Python version; installed versions (importlib.metadata) of numpy,
                         numba, faiss-cpu, torch, sentence-transformers
  * data_provenance      verbatim copy of the provenance fields of data/META.json
Reads only /proc, /sys, /etc/os-release, installed package metadata and data/META.json.
Usage: .venv/bin/python scripts/record_environment.py
"""
from __future__ import annotations

import json
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "environment.json"
META_FIELDS = ("dataset", "dataset_revision", "model", "model_revision", "max_seq_length",
               "N_full_corpus", "n_rows", "n_queries", "d")
PACKAGES = ("numpy", "numba", "faiss-cpu", "torch", "sentence-transformers")


def cpuinfo():
    model, cores, threads = None, set(), 0
    phys = core = None
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if ":" not in line:
            if phys is not None or core is not None:
                cores.add((phys, core))
            phys = core = None
            continue
        k, v = (s.strip() for s in line.split(":", 1))
        if k == "processor":
            threads += 1
        elif k == "model name" and model is None:
            model = v
        elif k == "physical id":
            phys = v
        elif k == "core id":
            core = v
    if phys is not None or core is not None:
        cores.add((phys, core))
    return model, len(cores), threads


def size_to_bytes(s: str) -> int:
    m = re.fullmatch(r"\s*(\d+)\s*([KMG]?)(i?B)?\s*", s)
    if not m:
        raise ValueError(f"cannot parse cache size {s!r}")
    return int(m.group(1)) * {"": 1, "K": 2**10, "M": 2**20, "G": 2**30}[m.group(2)]


def l3_bytes():
    p = Path("/sys/devices/system/cpu/cpu0/cache/index3/size")
    if p.exists():
        return size_to_bytes(p.read_text()), str(p)
    out = subprocess.run(["lscpu"], capture_output=True, text=True, check=True).stdout
    for line in out.splitlines():
        if line.startswith("L3 cache:"):
            return size_to_bytes(line.split(":", 1)[1].split("(")[0]), "lscpu"
    raise RuntimeError("L3 cache size not found")


def mem_total_gib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemTotal:"):
            kb = int(line.split()[1])
            return kb * 1024 / 2**30
    raise RuntimeError("MemTotal not found")


def os_name():
    p = Path("/etc/os-release")
    if p.exists():
        for line in p.read_text().splitlines():
            if line.startswith("PRETTY_NAME="):
                return line.split("=", 1)[1].strip().strip('"')
    return platform.system()


def main():
    model, cores, threads = cpuinfo()
    l3, l3_src = l3_bytes()
    versions = {}
    for pkg in PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    meta = json.loads((ROOT / "data" / "META.json").read_text())
    env = {
        "recorded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cpu_model": model,
        "cpu_cores": cores,
        "cpu_threads": threads,
        "l3_cache_bytes": l3,
        "l3_cache_source": l3_src,
        "mem_total_gib": round(mem_total_gib(), 3),
        "os": os_name(),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "versions": versions,
        "data_provenance": {k: meta[k] for k in META_FIELDS},
        "data_provenance_source": "data/META.json",
    }
    OUT.write_text(json.dumps(env, indent=2) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    print(json.dumps(env, indent=2))


if __name__ == "__main__":
    sys.exit(main())
