#!/usr/bin/env bash
# Run every verification script and store its output in results/.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results
for s in scripts/0*.py; do
    name=$(basename "$s" .py)
    echo "== $name"
    python "$s" | tee "results/$name.txt"
done
