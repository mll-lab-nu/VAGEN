#!/usr/bin/env bash
# Build the docs into site/, as Read the Docs does (.readthedocs.yaml).
#
#   pip install -r docs/requirements.txt && bash scripts/build_docs.sh
#
# The theme folds the left bar into a menu below 1220px. Its breakpoints are not a setting, so
# they are changed in the built files: the bar, with every section open, shows from 768px up.
# A new Zensical version may need new patterns here; the checks below stop the build if so.
set -euo pipefail
cd "$(dirname "$0")/.."

"${ZENSICAL:-zensical}" build --strict --clean

css=(site/assets/stylesheets/classic/main.*.css)
js=(site/assets/javascripts/bundle.*.js)
for f in "${css[@]}" "${js[@]}"; do
    grep -q '76\.25em' "$f" || { echo "build_docs: no 76.25em breakpoint in $f" >&2; exit 1; }
done
sed -i -E 's/\b(60|76\.25)em\)/48em)/g; s/\b(59\.984375|76\.234375)em\)/47.984375em)/g' "${css[@]}" "${js[@]}"
if grep -Eq '\b(60|76\.25|59\.984375|76\.234375)em\)' "${css[@]}" "${js[@]}"; then
    echo "build_docs: a breakpoint was not changed" >&2; exit 1
fi
