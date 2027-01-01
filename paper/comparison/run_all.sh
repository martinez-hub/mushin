#!/usr/bin/env bash
# Put every tool through the probes: an environment for each, with the versions
# its requirements.txt pins, then `probes.py`. Needs uv.
#
#   paper/comparison/run_all.sh [tool ...]     # every tool unless given
#
# ENVS is where the environments go (a temporary folder unless set) and RESULTS
# where the results do (paper/results/comparison). A second run, saved elsewhere,
# has to agree with the first: experiments/report.py --against THERE
set -euo pipefail
cd "$(dirname "$0")"
results=${RESULTS:-$PWD/../results/comparison}
envs=${ENVS:-$(mktemp -d)}
mkdir -p "$results"
tools=("$@")
[ ${#tools[@]} -gt 0 ] || tools=(tools/*/)
failed=()
for tool in "${tools[@]}"; do
  name=$(basename "$tool")
  python=$envs/$name/env/bin/python
  if [ ! -x "$python" ]; then
    version=3.13
    if [ -f "tools/$name/.python-version" ]; then
      version=$(cat "tools/$name/.python-version")
    fi
    uv venv -q -p "$version" "$envs/$name/env"
    uv pip install -q --python "$python" -r "tools/$name/requirements.txt" psutil ||
      { rm -rf "${envs:?}/$name"; exit 1; } # or the next run would take it as it is
  fi
  echo "== $name"
  # A tool that fails a probe still has a result; one that cannot run has none.
  "$python" probes.py "tools/$name" --python "$python" \
    --save "$results/$name.json" || failed+=("$name")
done
[ ${#failed[@]} -eq 0 ] || { echo "no result: ${failed[*]}" >&2; exit 1; }
