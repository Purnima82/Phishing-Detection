#!/usr/bin/env bash
# Render build step: install deps, then train the model if no artifact is committed.
set -euo pipefail
echo "=== PhishGuard AI - build ==="
pip install -r requirements.txt
if [ ! -f "models/phishguard_live.joblib" ]; then
  echo "No model artifact found - training..."
  python -m ml.train
else
  echo "Model artifact present - skipping training."
fi
echo "=== build complete ==="
