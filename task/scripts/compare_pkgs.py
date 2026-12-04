#!/usr/bin/env python3
"""Compare hall-transfer packages: notices, member hashes, key CSV summaries."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path("/workspace/task/extract")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_csv(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def csv_digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:12]


def main():
    pkgs = ["pilot-fixture"] + [f"receipts-C{i}" for i in range(51, 60)]
    # 1) notices
    print("=== notices ===")
    for name in pkgs:
        n = json.loads((ROOT / name / "notice.json").read_text())
        print(f"{name:16s} {n}")

    # 2) member digest matrix for key files
    keys = ["bench-clock-gates.csv", "cycling-bridge-cal.csv", "settled-bridge-cal.csv",
            "tilt-session-relative-field.csv"]
    print("\n=== top-level CSV digests ===")
    for k in keys:
        row = []
        for name in pkgs:
            p = ROOT / name / k
            row.append(csv_digest(p) if p.exists() else "MISSING")
        print(f"{k:38s} " + " ".join(f"{d[:8]:>8s}" for d in row))
        print(f"{'':38s} " + " ".join(f"{n[-3:]:>8s}" for n in pkgs))

    print("\n=== per-mount member digests (zip + csv) ===")
    mounts = ["low", "near", "high", "installed"]
    for m in mounts:
        for f in ["positive.zip", "negative.zip", "mount-raw.csv", "thermal-raw.csv"]:
            line = f"{m}/{f:16s} "
            for name in pkgs:
                p = ROOT / name / m / f
                line += (csv_digest(p) if p.exists() else "MISSING") + " "
            print(line)
        print(f"{'':22s}" + " ".join(f"{n[-3:]:>12s}" for n in pkgs))


if __name__ == "__main__":
    main()
