#!/usr/bin/env bash
# Bring-up: single FP16 TP8 instance with PLE/Engram host offload.
# Thin wrapper around the verified script in scripts/.
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec bash "$(dirname "$0")/../scripts/serve_qwen4_tp8.sh"
