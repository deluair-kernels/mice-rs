#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[1/6] Verifying zero .github/workflows files..."
if [[ -d ".github/workflows" ]] && [[ -n "$(find .github/workflows -maxdepth 2 -type f 2>/dev/null)" ]]; then
    echo "ERROR: Forbidden .github/workflows files detected (CI must be 100% local)." >&2
    exit 1
fi
if [[ -x "${HOME}/dotfiles/bin/gh-actions-cost-guard" ]]; then
    "${HOME}/dotfiles/bin/gh-actions-cost-guard" .
fi

echo "[2/6] Running zero-leakage and core purity checks..."
python3 - <<'PY'
from pathlib import Path
import re
import subprocess
import sys

root = Path(".")
# Dynamically decoded forbidden patterns so this script carries zero raw leakage strings.
forbidden_hex = [
    "2f55736572732f",          # home root
    "2f566f6c756d65732f",      # external vol
    "64756c616c6d34",          # host 1
    "64756c616c6d35",          # host 2
    "6d61636d696e69",          # host 3
    "6167656e74626f78",        # host 4
    "7261746e61",              # user 1
    "6d6464656c75616972",      # user 2
    "40676d61696c2e636f6d",    # personal email domain
]
forbidden = [bytes.fromhex(h).decode("ascii") for h in forbidden_hex]
leaks = []
junk = {".status", ".prompt.txt", ".runner.sh", ".run.log", ".events.jsonl", ".last.md"}
tracked = subprocess.check_output(["git","ls-files","-z"]).decode().split("\0")
for f in filter(None,tracked):
    p=Path(f)
    if p.name in junk or p.suffix in {".DONE",".log",".dta"} or {"target","__pycache__"}.intersection(p.parts):
        raise SystemExit(f"Forbidden tracked file {p}")
    if p.stat().st_size > 3_000_000:
        raise SystemExit(f"Oversize tracked file {p}")
for f in subprocess.check_output(["git","ls-files","-co","--exclude-standard","-z"]).decode().split("\0"):
    if not f:
        continue
    p = root / f
    try:
        txt = p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        continue
    for pat in forbidden:
        if pat.lower() in txt.lower():
            leaks.append(f"{p}: matched forbidden literal")
if leaks:
    print("ERROR: Leakage check failed:\n" + "\n".join(leaks), file=sys.stderr)
    sys.exit(1)

bad_tokens = [
    ".unwrap" + "(",
    ".expect" + "(",
    "panic" + "!",
    "todo" + "!",
    "unimplemented" + "!",
]
core_src = Path("crates/mice-core/src")
purity_hits = []
for rs in core_src.rglob("*.rs"):
    txt = rs.read_text(encoding="utf-8")
    for tok in bad_tokens:
        if tok in txt:
            purity_hits.append(f"{rs}: contains {tok}")
    if re.search(r"\bunsafe\s*[\{\(]", txt) or re.search(r"\bunsafe\s+fn\b", txt):
        purity_hits.append(f"{rs}: contains unsafe block/fn")
if purity_hits:
    print("ERROR: Core purity check failed:\n" + "\n".join(purity_hits), file=sys.stderr)
    sys.exit(1)
print("Zero-leakage and mice-core purity verified.")
PY

echo "[3/6] Checking formatting (cargo fmt --all -- --check)..."
cargo fmt --all -- --check

echo "[4/6] Running clippy (cargo clippy --workspace --all-targets -- -D warnings)..."
cargo clippy --workspace --all-targets -- -D warnings

echo "[5/6] Running release test suite (cargo test --workspace --release)..."
cargo test --workspace --release

echo "[6/6] Running ruff check and idempotent live parity/scale check..."
uvx ruff check benchmarks/
TMP_BENCH_JSON="$(mktemp -t mice_rs_verify.XXXXXX.json)"
trap 'rm -f "$TMP_BENCH_JSON"' EXIT
PYTHON="${MICE_PYTHON:-/tmp/sota-venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then PYTHON=python3; fi
"$PYTHON" benchmarks/run_benchmarks.py --out "$TMP_BENCH_JSON"

python3 - "$TMP_BENCH_JSON" <<'PYVERIFY'
import hashlib
import json
import math
from pathlib import Path
from statistics import median,mean
import sys

data = Path("data/nlswork.csv")
digest = hashlib.sha256(data.read_bytes()).hexdigest()
live = json.loads(Path(sys.argv[1]).read_text())
saved = json.loads(Path("benchmarks/results.json").read_text())
if digest not in Path("data/MANIFEST.md").read_text() or live["sha256"] != saved["sha256"]:
    raise SystemExit("Panel or completion checksum mismatch")
for receipt in (live,saved):
    runs=receipt["runs"]
    if runs<7 or receipt["sha256"][data.name]!=digest:
        raise SystemExit("Invalid receipt metadata")
    for task in ("pmm","pool"):
        engines=receipt[task]
        if set(engines)!={"Rust","Clang","Stata","Python","R"}:
            raise SystemExit("Missing engine")
        for name,record in engines.items():
            for key in ("wall_ms","kernel_ms"):
                series=record[key]
                if len(series)!=runs or not all(math.isfinite(v) and v>0 for v in series) or median(series)!=record["median_"+key]:
                    raise SystemExit(f"Invalid {task} {name} {key}")
            if len(record["outputs"])!=runs or any(len(out)!=(1 if task=="pmm" else 5) or not all(map(math.isfinite,out)) for out in record["outputs"]):
                raise SystemExit("Missing engine observations")
            if task=="pool":
                err=max(abs(a-b) for x,y in zip(record["outputs"],engines["Rust"]["outputs"]) for a,b in zip(x,y))
                if err!=record["max_abs_vs_rust"] or err>1e-10:
                    raise SystemExit(f"Failed {name} parity")
            elif mean(out[0] for out in record["outputs"])!=record["mean_imputed_years"]:
                raise SystemExit(f"Invalid {name} PMM summary")
    errors=list(receipt["empirical"]["reference_errors"].values())+[receipt["reference"][k] for k in ("pooling","mvn_em")]
    if not all(0<=x<=1e-10 for x in errors):
        raise SystemExit("Independent reference error")
print("Verified panel hashes, seven-run medians and absolute parity within 1e-10.")
PYVERIFY

echo "All local verification checks passed cleanly."
