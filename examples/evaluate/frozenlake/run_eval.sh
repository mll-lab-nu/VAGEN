#!/usr/bin/env bash
# frozenlake | evaluate against any OpenAI-compatible endpoint named in the config
#
#   bash examples/evaluate/frozenlake/run_eval.sh [config.yaml] [overrides...]
#   e.g. ... run_eval.sh examples/evaluate/frozenlake/config.yaml backends.openrouter.model=openai/gpt-4o

set -xeuo pipefail

python3 -m vagen.evaluation --config "${1:-$(dirname "$0")/config.yaml}" "${@:2}"
