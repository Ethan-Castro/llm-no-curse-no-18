#!/bin/bash
: "${OPENROUTER_API_KEY:?Set OPENROUTER_API_KEY first}"
cd /Users/ethancastro/llm-no-curse-no-18
python3 -m kidschat.dialogues.generate_dialogues \
    --output dialogues/kidschat_dialogues.jsonl \
    --num-dialogues 5000 \
    --variations-per-topic 200
