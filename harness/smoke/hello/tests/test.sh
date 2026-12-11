#!/bin/bash
# Reward 1 only if the script exists and the file holds exactly 1..12 squared.
mkdir -p /logs/verifier
want=$(python3 -c 'print("\n".join(str(i*i) for i in range(1, 13)))')
got=$(cat /app/output/squares.txt 2>/dev/null | sed -e 's/[[:space:]]*$//')
if [ -f /app/make.py ] && [ "$got" = "$want" ]; then r=1.0; else r=0.0; fi
echo "{\"reward\": $r}" > /logs/verifier/reward.json
