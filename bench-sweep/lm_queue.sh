#!/bin/bash
# Sequential KLD runs; skips anything already in results/lm.jsonl. One model in memory at a time.
cd "$(dirname "$0")"
export HF_HOME=/Volumes/SDrive/lvw-clone/.hf HF_TOKEN=$(cat ~/.cache/huggingface/token) TOKENIZERS_PARALLELISM=false
export OV_CACHE_DIR=/Volumes/SDrive/lvw-clone/.ov-cache TMPDIR=/Volumes/SDrive/lvw-clone/.tmp; mkdir -p "$TMPDIR"
MLXPY=~/.venvs/hf-calibrate/bin/python; OVPY=~/.venvs/hf-ov/bin/python
have() { grep -q "\"variant\": \"$1\"" results/lm.jsonl 2>/dev/null; }
run() { # name cmd...
  have "$1" && return; echo "$(date +%T) start $1"
  "${@:2}" 2> "logs/$(echo "$1" | tr / _).err" | tail -1 | grep '^{' >> results/lm.jsonl && echo "$(date +%T) ok $1" || echo "$(date +%T) FAIL $1"
}
mkdir -p logs
fam() { # base, then variants as kind:repo[:sub]
  local base=$1; shift; local W=work/$base
  [ -f "$W/meta.json" ] || { echo "$(date +%T) ref $base"; $MLXPY lm_kld.py ref "Lucasgitguy-co/$base" "$W" 2> "logs/ref-$base.err" | tail -1; }
  [ -f "$W/meta.json" ] || { echo "FAIL ref $base"; return; }
  for v in "$@"; do IFS=: read -r k r s <<< "$v"
    if [ "$k" = mlx ]; then run "Lucasgitguy-co/$r" $MLXPY lm_kld.py mlx "Lucasgitguy-co/$r" "$W"
    else run "Lucasgitguy-co/$r/$s" $OVPY lm_kld.py ov "Lucasgitguy-co/$r" "$W" "$s"; fi
  done
  rm -f "$W"/ref-*.npy  # reference log-probs are large; numbers are in results/lm.jsonl
}
fam K2-Horizon-0.9B-System1 mlx:K2-Horizon-0.9B-System1-MLX-8bit mlx:K2-Horizon-0.9B-System1-MLX-4bit ov:K2-Horizon-0.9B-System1-OpenVINO:int8 ov:K2-Horizon-0.9B-System1-OpenVINO:int4
fam LvW-Dictate-1.5B mlx:LvW-Dictate-1.5B-MLX-8bit mlx:LvW-Dictate-1.5B-MLX-4bit ov:LvW-Dictate-1.5B-OpenVINO:int8 ov:LvW-Dictate-1.5B-OpenVINO:int4
fam MiniCPM5-2B-Pi-Arete-f04bd1bc mlx:MiniCPM5-2B-Pi-Arete-f04bd1bc-MLX-4bit ov:MiniCPM5-2B-Pi-Arete-f04bd1bc-OpenVINO:int8 ov:MiniCPM5-2B-Pi-Arete-f04bd1bc-OpenVINO:int4
fam Qwen3.5-2B-Pi-Arete-36124c01 mlx:Qwen3.5-2B-Pi-Arete-36124c01-MLX-4bit ov:Qwen3.5-2B-Pi-Arete-36124c01-OpenVINO:int8 ov:Qwen3.5-2B-Pi-Arete-36124c01-OpenVINO:int4
fam K2-Horizon-4x0.9B-MoE-heretic mlx:K2-Horizon-4x0.9B-MoE-heretic-MLX-8bit mlx:K2-Horizon-4x0.9B-MoE-heretic-MLX-4bit ov:K2-Horizon-4x0.9B-MoE-heretic-OpenVINO:int8 ov:K2-Horizon-4x0.9B-MoE-heretic-OpenVINO:int4
fam K2-Horizon-4x0.9B-MoE-Cyber ov:K2-Horizon-4x0.9B-MoE-Cyber-OpenVINO:int8 ov:K2-Horizon-4x0.9B-MoE-Cyber-OpenVINO:int4
fam minicpm-mermaid-heretic mlx:minicpm-mermaid-heretic-MLX-8bit mlx:minicpm-mermaid-heretic-MLX-4bit
fam minicpm-mermaid-heretic-trial65 mlx:minicpm-mermaid-heretic-trial65-MLX-8bit mlx:minicpm-mermaid-heretic-trial65-MLX-4bit
echo "$(date +%T) queue done"
