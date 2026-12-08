#!/bin/bash
# OCR MLX evals, after the LM queue (one GPU job at a time). Results -> results/ocr.jsonl
cd "$(dirname "$0")"
while pgrep -f lm_queue.sh >/dev/null; do sleep 30; done
export HF_HOME=/Volumes/SDrive/lvw-clone/.hf HF_TOKEN=$(cat ~/.cache/huggingface/token) TOKENIZERS_PARALLELISM=false
P=~/.venvs/hf-calibrate/bin/python; PROJ=/Volumes/SDrive/Ultimate-ocr-v4; RUN=$PROJ/runs/8c24f6d2d63728b6f371
have() { grep -q "\"variant\": \"$1\"" results/ocr.jsonl 2>/dev/null; }
for spec in Ultimate-OCR-4-MLX:Ultimate-OCR-4: Ultimate-OCR-v3-MLX:Ultimate-OCR-4: Ultimate-OCR-v2-MLX:Ultimate-OCR-4: Ultimate-OCR-4-Autocorrect-MLX:Ultimate-OCR-4-Autocorrect:autocorrect; do
  IFS=: read -r repo run mode <<< "$spec"
  have "Lucasgitguy-co/$repo" && continue
  echo "$(date +%T) start $repo"
  $P ocr_mlx_eval.py $PROJ "Lucasgitguy-co/$repo" "$RUN/$run" $mode 2> "logs/ocr-$repo.err" | grep '^{' >> results/ocr.jsonl && echo "$(date +%T) ok $repo" || echo "$(date +%T) FAIL $repo"
done
echo "$(date +%T) ocr queue done"
