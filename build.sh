#!/usr/bin/env bash
# Render build step. The model is trained here, not committed: XGBoost model files are
# tied to the library version that wrote them, so an artifact built on a laptop can fail to
# load on the server.
set -euo pipefail
echo "=== PhishGuard AI - build ==="
pip install -r requirements.txt
python -m ml.train
echo "=== build complete ==="
