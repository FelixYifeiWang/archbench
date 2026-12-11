#!/bin/bash
# Smoke-test every candidate model on the hello task with harness v2 at its default effort.
set -euo pipefail
export PATH=~/.local/bin:$PATH
cd ~/archbench
MODELS=(
  anthropic/claude-fable-5-2 anthropic/claude-fable-5-1 anthropic/claude-fable-5
  anthropic/claude-opus-5-5 anthropic/claude-opus-5 anthropic/claude-opus-4-8 anthropic/claude-opus-4-7
  anthropic/claude-opus-4-6 anthropic/claude-opus-4-5-20251101
  anthropic/claude-sonnet-5-5 anthropic/claude-sonnet-5 anthropic/claude-sonnet-4-6
  anthropic/claude-haiku-5-5 anthropic/claude-haiku-4-5-20251001
  openai/gpt-6.2-sol openai/gpt-6.2-astra openai/gpt-6.1-sol openai/gpt-6.1-terra
  openai/gpt-6-sol openai/gpt-6-astra openai/gpt-6-luna
  openai/gpt-5.6-sol openai/gpt-5.6-terra openai/gpt-5.6-luna
  openai/gpt-5.5 openai/gpt-5.4 openai/gpt-5.4-mini openai/gpt-5.4-nano openai/gpt-5.3-codex
  openai/gpt-5.2 openai/gpt-5.1 openai/gpt-5 openai/gpt-5-mini openai/gpt-5-nano openai/o3
  openai/gpt-4.1 openai/gpt-4.1-mini openai/gpt-4o openai/gpt-4o-mini openai/chat-latest
)
ARGS=()
for m in "${MODELS[@]}"; do ARGS+=(-m "$m"); done
PYTHONPATH=~/archbench/src/harness harbor run -p src/harness/smoke -a archbench_agent.agent:ArchbenchAgent "${ARGS[@]}" \
  --ak max_turns=20 -k 1 -n 20 --env-file ~/archbench/.env -o jobs --job-name "${1:-smoke-all}" -y -q
