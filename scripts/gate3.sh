#!/bin/bash
# Gate 3 of LvW-Clone v2. Needs the MLX server on port 1919 and the cleaned samples (clean_refs reuse, with and without --clean).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${TOOLS:-$HOME/lvw-clone-tools}/.venv/bin/python"
A=old-noisy,fuse-old,half-noisy,old-clean B=old-reuse,old-v1,fuse-old-clean,half-clean
"$PY" -m lvw_clone.eval_voices embed gate-other
"$PY" -m lvw_clone.eval_voices tts gate-other --conds $A
"$PY" -m lvw_clone.eval_voices score gate-other --wer --conds $A > logs/gate3-a.log 2>&1 & one=$!
"$PY" -m lvw_clone.eval_voices tts gate-other --conds $B
"$PY" -m lvw_clone.eval_voices score gate-other --wer --conds $B > logs/gate3-b.log 2>&1
wait $one
"$PY" -m lvw_clone.gate3
