#!/bin/bash
# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
#
# Start the multi-node test cluster in Docker, for the tests marked
# `slurm_multinode` (CI's `slurm-multinode` job runs it):
#
#   tests/slurm_multinode/start.sh DIR...
#
# Three containers on one network: mushin-slurm-ctl (host name `ctl`: the
# controller, with accounting, and the first login node) and
# mushin-slurm-c1, mushin-slurm-c2 (compute nodes `c1` and `c2`; `c1` is
# also the second login node). Each DIR is shared with every container at its
# own path: the checkout, its virtual environment's interpreter (`uv python
# dir`) and the tests' temporary directory, so a driver, a job and the test
# see one filesystem, as a cluster's nodes do. The containers run commands as
# the user who runs this script (docker exec -u), who owns those
# directories; run it as that user. Containers left by an earlier start are
# replaced.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
image=mushin-slurm-multinode
network=mushin-slurm

docker build -q -t "$image" "$here" >/dev/null
for name in ctl c1 c2; do docker rm -f "mushin-slurm-$name" >/dev/null 2>&1 || true; done
docker network rm "$network" >/dev/null 2>&1 || true
docker network create "$network" >/dev/null

state=$(mktemp -d)
head -c 1024 /dev/urandom >"$state/munge.key"
chmod 644 "$state/munge.key"
shared=()
for dir in "$@"; do
  dir=$(cd "$dir" && pwd -P)
  shared+=(-v "$dir:$dir")
done
for name in ctl c1 c2; do
  role=node
  [ "$name" = ctl ] && role=ctl
  docker run -d --name "mushin-slurm-$name" --hostname "$name" \
    --network "$network" --network-alias "$name" --shm-size 1g \
    -e HOST_USER="$(id -un)" -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" \
    -v "$here:/mnt/cluster:ro" \
    -v "$here/../slurm_cluster/slurmdbd.conf:/mnt/slurmdbd.conf:ro" \
    -v "$state/munge.key:/mnt/munge.key:ro" \
    "${shared[@]}" "$image" "$role" >/dev/null
done

ctl() { docker exec -u "$(id -u):$(id -g)" mushin-slurm-ctl "$@"; }
for _ in $(seq 120); do
  if [ "$(ctl sinfo -h -N -o %T 2>/dev/null | grep -cx idle)" = 2 ]; then
    # The association must reach the controller before the user's job runs.
    if ctl srun -N 2 --chdir=/tmp -o /dev/null true 2>/dev/null; then
      ctl sinfo -N
      echo "start.sh: the cluster runs jobs on both nodes"
      exit 0
    fi
  fi
  sleep 1
done
echo "start.sh: the cluster did not come up" >&2
for name in ctl c1 c2; do
  docker exec "mushin-slurm-$name" sh -c 'tail -n 30 /var/log/slurm/*.log' >&2 || true
  docker logs --tail 30 "mushin-slurm-$name" >&2 || true
done
exit 1
