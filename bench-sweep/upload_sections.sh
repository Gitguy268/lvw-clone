#!/bin/bash
# upload_sections.sh REPO... : push sections/<repo>.md to each card and record it in the ledger
cd "$(dirname "$0")"
export HF_HOME=/Volumes/SDrive/lvw-clone/.hf HF_TOKEN=$(cat ~/.cache/huggingface/token)
for f in "$@"; do
  u=$(~/lvw-clone-tools/.venv/bin/python card.py "Lucasgitguy-co/$f" "sections/$f.md" 2>&1 | tail -1)
  case "$u" in https*) python3 ledger_set.py "$f" status=done "card=$u" date=2026-12-08 >/dev/null; echo "ok $f";; *) echo "FAIL $f $u";; esac
done
