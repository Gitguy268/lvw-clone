#!/bin/bash
# Gate of LvW-Clone v2 (see PROGRESS.md). Needs the ZONOS3-Mini MLX server on port 1919, started without --spk-encoder.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${TOOLS:-$HOME/lvw-clone-tools}/.venv/bin/python"
TAG="${TAG:-v2}"
MODEL="${MODEL:-out/encoder/model.safetensors}"
ALL="libritts-other libritts-musan libritts-musan-harsh"
for s in $ALL; do "$PY" -m lvw_clone.eval_clone embed --set "$s" --model "$MODEL" --tag "$TAG"; done
"$PY" -m lvw_clone.eval_clone clean --set libritts-other --model runs/r2/final --tag r2
for c in isolator reuse; do "$PY" -m lvw_clone.clean_refs $c --set libritts-other; done
"$PY" -m lvw_clone.eval_clone tts --set libritts-other --tag r2 --conds lvw
for s in $ALL; do
  extra=""; [ "$s" = libritts-other ] && extra=,isolator,reuse
  "$PY" -m lvw_clone.eval_clone tts --set "$s" --tag "$TAG" --conds noisy,enc,clean,clean_enc$extra
  "$PY" -m lvw_clone.eval_clone score --set "$s" --tag "$TAG" --conds noisy,enc,clean,clean_enc$extra
done
"$PY" -m lvw_clone.eval_clone score --set libritts-other --tag r2 --conds lvw
"$PY" -m lvw_clone.encoder_gate --tag "$TAG"
