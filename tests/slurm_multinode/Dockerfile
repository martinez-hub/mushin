# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
#
# The image of each machine of the multi-node test cluster (start.sh): the
# controller, which is also the first login node, and the compute nodes.
# Debian 13's SLURM (24.11) can run without cgroups (`CgroupPlugin=disabled`,
# cgroup.conf), which slurmd in a container needs on a cgroup v2 host such as
# CI's runners; Ubuntu 24.04's (23.11) cannot. Python is not installed: the
# tests' interpreter and environment are mounted from the host at the same
# paths (start.sh), so a job runs the code the driver runs.
FROM debian:trixie-slim
RUN apt-get update -qq \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
        mariadb-server munge procps slurm-client slurmctld slurmd slurmdbd \
    && rm -rf /var/lib/apt/lists/*
COPY node.sh /usr/local/bin/node.sh
ENTRYPOINT ["/usr/local/bin/node.sh"]
