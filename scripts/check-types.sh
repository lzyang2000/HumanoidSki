#!/usr/bin/env bash
set -euo pipefail

# mjlab ships the stubs for MuJoCo's pybind classes in its source checkout,
# outside of the Python wheel. Reuse the exact revision fetched by uv sync.
rev=$(sed -nE 's/^mjlab = .*rev = "([a-f0-9]{7}).*/\1/p' pyproject.toml)
cache="${UV_CACHE_DIR:-$(uv cache dir)}"
for stubs in "$cache"/git-*/checkouts/*/"$rev"*/typings; do
    if [[ -e "$stubs/mujoco/__init__.pyi" ]]; then
        exec .venv/bin/ty check --extra-search-path "$stubs" "$@"
    fi
done
echo "Missing the mjlab checkout in the uv cache. Set up the project with uv sync first." >&2
exit 1
