#!/bin/bash
# Full evaluation: same harness (terminus-2) for every model. Runs on the host, detached.
set -euo pipefail
export PATH=~/.local/bin:$PATH
cd ~/archbench
JOB=${1:-eval-v1}
harbor run -p harbor-tasks -a terminus-2 \
  -m anthropic/claude-fable-5-2 -m anthropic/claude-opus-5-5 -m anthropic/claude-sonnet-5-5 \
  -m openai/gpt-6.2-astra -m openai/gpt-6.2-sol \
  -k 2 -n 12 \
  --ak max_turns=60 --ak disable_web_search=true \
  --ak 'llm_call_kwargs={"max_tokens": 64000, "timeout": 1200, "num_retries": 2}' \
  --env-file ~/archbench/.env -o jobs --job-name "$JOB" -y -q
