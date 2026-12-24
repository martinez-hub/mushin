#!/usr/bin/env bash
# The environment CI's Linux jobs test in, made in .venv in about 15 seconds:
#
#   scripts/ci_env.sh PYTHON [highest|lowest-direct] [--group NAME | --extra NAME]...
#
# `highest` (the default) is what uv.lock holds, with one difference: the CPU
# build of the locked PyTorch. The one PyPI has for Linux brings 4 GB of CUDA
# libraries, which no runner has a GPU for, and with them a job spends a minute
# on its environment, cached or not. CI's full run tests the lock's own build
# (`test-full`). `lowest-direct` is the oldest versions pyproject.toml admits.
#
# The dev group and the eval and lightning extras are always in. Run what is
# installed with `uv run --no-sync`: a plain `uv run` would sync to the lock,
# CUDA libraries and all.
set -euo pipefail
python=$1
resolution=${2:-highest}
shift $(($# < 2 ? $# : 2))
wanted=$(mktemp)
trap 'rm -f "$wanted"' EXIT

uv venv --quiet --python "$python"
if [ "$resolution" = highest ]; then
  # Every locked package but torch and what only its CUDA build needs, with
  # their hashes, and --no-deps, so that nothing is resolved anew.
  mapfile -t skipped < <(
    sed -nE 's/^name = "(torch|triton|(cuda|nvidia)-.*)"$/--no-emit-package=\1/p' uv.lock
  )
  uv export --quiet --frozen --extra eval --extra lightning "$@" \
    --no-emit-project "${skipped[@]}" --output-file "$wanted"
  uv pip install --quiet --no-deps -r "$wanted"
  torch=$(sed -n '/^name = "torch"$/{n;s/^version = "\(.*\)"$/\1/p}' uv.lock)
  uv pip install --quiet --no-deps --torch-backend cpu "torch==$torch"
  uv pip install --quiet --no-deps --editable .
else
  uv pip install --quiet --torch-backend cpu --resolution "$resolution" \
    --group dev --editable ".[eval,lightning]"
fi
uv pip check
uv pip list

# Compiled now, on every CPU: otherwise each of the first processes to import
# torch compiles it for itself. Without what the suite does not import.
.venv/bin/python -W ignore -m compileall -q -j 0 -x '/(tests|networkx|debugpy)/' \
  .venv/lib
