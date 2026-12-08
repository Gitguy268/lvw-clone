#!/bin/bash
# LvW-Clone pipeline. Stages: setup | train | eval | export | convert | check
#   bash run.sh setup      venvs + the ZONOS3-Mini checkout and files this needs
#   bash run.sh train      fine-tune the cleaner (MPS, resumable): runs/r1 (750 steps), then runs/r2 (1500 steps)
#   bash run.sh eval       clean the held-out references, clone them with ZONOS3-Mini (MLX server), score
#   bash run.sh export     out/normal (the Hugging Face folder)
#   bash run.sh convert    out/mlx, out/gguf (f32, f16)
#   bash run.sh check      every format against PyTorch on CPU
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
TOOLS="${TOOLS:-$HOME/lvw-clone-tools}"
RTOOLS="${RTOOLS:-$HOME/re-use-lite-tools}"   # audio.cpp, .venv-mlx and .venv-gguf from Gitguy268/re-use-lite
PY="$TOOLS/.venv/bin/python"
ZPY="$TOOLS/zonos-venv/bin/python"
ZONOS_COMMIT=77a3bafdeb2eb2b99d1c15d2bf3339b6062bfc74
MODEL="${MODEL:-runs/r2/final}"
export HF_HOME="${HF_HOME:-$ROOT/.hf}"

case "${1:-}" in
setup)
  mkdir -p "$TOOLS" upstream
  [ -x "$PY" ] || { uv venv -q -p 3.12 "$TOOLS/.venv"; uv pip install -q -p "$PY" -r requirements.txt; }
  [ -d upstream/ZONOS3-Mini ] || git clone -q https://github.com/Zyphra/ZONOS3-Mini upstream/ZONOS3-Mini
  git -C upstream/ZONOS3-Mini checkout -q "$ZONOS_COMMIT"
  git -C upstream/ZONOS3-Mini submodule update --init --depth 1 third_party/fusealign-multilingual
  [ -x "$ZPY" ] || (cd upstream/ZONOS3-Mini && UV_PROJECT_ENVIRONMENT="$TOOLS/zonos-venv" uv sync --locked --package zonos3-mlx)
  "$TOOLS/.venv/bin/hf" download Zyphra/ZONOS3-Mini speaker_encoders/ownmect_s2/ckpt_0037.pth gguf/backbone-ptq.gguf \
    gguf/zac-keep2.gguf gguf/spk-encoder.gguf gguf/steer.gguf --local-dir models/zonos3-mini
  "$TOOLS/.venv/bin/hf" download Lucasgitguy-co/RE-USE-Lite-Inworld --local-dir models/re-use-lite-inworld
  mkdir -p base && cp models/re-use-lite-inworld/{config.json,model.safetensors} base/
  ;;
train)
  # r1: the first run, stopped by hand at step 750 of a 3000-step schedule (see PROGRESS.md)
  caffeinate -i "$PY" -m lvw_clone.train --steps 3000 --stop-at 750 --every 250 --out runs/r1
  # r2: from r1's best, heavier speaker loss; the release is its last step (runs/r2/final)
  caffeinate -i "$PY" -m lvw_clone.train --init runs/r1/best --spk 2.5 --lr 1e-4 --accum 2 --steps 1500 \
    --every 250 --out runs/r2
  "$PY" -c "import torch,shutil,pathlib;from safetensors.torch import save_file;st=torch.load('runs/r2/resume.pt',map_location='cpu',weights_only=False);p=pathlib.Path('runs/r2/final');p.mkdir(exist_ok=True);save_file({k:v.contiguous() for k,v in st['model'].items()},str(p/'model.safetensors'));shutil.copy('runs/r2/best/config.json',p)"
  ;;
eval)
  "$PY" -m lvw_clone.evalset
  "$PY" -m lvw_clone.evalset --name libritts-musan-harsh --snr -5 5 --reverb --seed 1209
  for s in libritts-musan libritts-musan-harsh; do "$PY" -m lvw_clone.eval_clone clean --set $s --model "$MODEL" --tag r2; done
  "$ZPY" -m zonos3_mlx models/zonos3-mini/gguf/backbone-ptq.gguf --port 1919 > logs/zonos-server.log 2>&1 &
  server=$!
  trap 'kill $server 2>/dev/null || true' EXIT
  until curl -sf http://127.0.0.1:1919/v2/capabilities >/dev/null; do sleep 2; kill -0 $server; done
  for s in libritts-musan libritts-musan-harsh; do "$PY" -m lvw_clone.eval_clone tts --set $s --tag r2; done
  kill $server; wait $server 2>/dev/null || true
  for s in libritts-musan libritts-musan-harsh; do "$PY" -m lvw_clone.eval_clone score --set $s --tag r2; done
  ;;
export)
  "$PY" scripts/export.py --model "$MODEL" --out out/normal
  ;;
convert)
  rm -rf out/mlx out/gguf && mkdir -p out/gguf
  "$RTOOLS/.venv-mlx/bin/python" -m mlx_audio.convert --hf-path out/normal --mlx-path out/mlx --dtype float32
  for t in f32 f16; do
    "$RTOOLS/.venv-gguf/bin/python" scripts/convert_gguf.py --source out/normal \
      --output "out/gguf/lvw-clone-cleaner-$t.gguf" --audiocpp "$RTOOLS/ext/audio.cpp" --type "$t"
  done
  ;;
check)
  TOOLS="$RTOOLS" "$PY" scripts/check_formats.py --normal out/normal --mlx out/mlx \
    --gguf out/gguf/lvw-clone-cleaner-f32.gguf out/gguf/lvw-clone-cleaner-f16.gguf --work out/check
  cp out/check/report.json results/formats.json
  ;;
*)
  sed -n 2,9p "$0"; exit 1 ;;
esac
