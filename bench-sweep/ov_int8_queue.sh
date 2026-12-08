#!/bin/bash
cd "$(dirname "$0")"
while pgrep -f ocr_queue.sh >/dev/null; do sleep 30; done
export HF_HOME=/Volumes/SDrive/lvw-clone/.hf TOKENIZERS_PARALLELISM=false
echo "$(date +%T) start autocorrect ov int8"
~/.venvs/hf-ov/bin/python ov_int8_eval.py /Volumes/SDrive/Ultimate-ocr-v4/build/Ultimate-OCR-4-Autocorrect /Volumes/SDrive/Ultimate-ocr-v4/runs/8c24f6d2d63728b6f371/Ultimate-OCR-4-Autocorrect autocorrect > logs/ov-int8.out 2> logs/ov-int8.err && echo "$(date +%T) ok" || echo "$(date +%T) FAIL"
