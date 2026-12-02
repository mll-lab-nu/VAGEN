#!/usr/bin/env bash
# primitive_skill | evaluate against any OpenAI-compatible endpoint named in the config
#
#   bash examples/evaluate/primitive_skill/run_eval.sh [config.yaml] [overrides...]
#   e.g. ... run_eval.sh examples/evaluate/primitive_skill/config.yaml backends.openrouter.model=openai/gpt-4o

set -xeuo pipefail

python3 -m vagen.evaluation --config "${1:-$(dirname "$0")/config.yaml}" "${@:2}"
