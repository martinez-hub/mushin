#!/bin/bash
# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
#
# A machine of the multi-node test cluster, as start.sh runs it: `node.sh
# ctl` (the controller, its accounting and the first login node) or
# `node.sh node` (a compute node). It installs the configs and the munge key
# start.sh mounts under /mnt, makes the tests' user (HOST_USER, HOST_UID,
# HOST_GID: the host's user, who owns the shared directories) and two users
# of one group for the tests that need two, starts the daemons, then stays
# up. Each daemon logs under /var/log/slurm.
set -euo pipefail
role=${1:?ctl or node}

install -m 644 /mnt/cluster/slurm.conf /mnt/cluster/cgroup.conf /etc/slurm/
sed "s/@HOST@/ctl/g" /mnt/slurmdbd.conf >/etc/slurm/slurmdbd.conf
chown slurm:slurm /etc/slurm/slurmdbd.conf
chmod 600 /etc/slurm/slurmdbd.conf
install -o munge -g munge -m 400 /mnt/munge.key /etc/munge/munge.key
mkdir -p /var/spool/slurmctld /var/spool/slurmd /var/log/slurm /run/munge /run/mysqld
chown slurm:slurm /var/spool/slurmctld /var/log/slurm
chown munge:munge /run/munge
chown mysql:mysql /run/mysqld

if [ "${HOST_UID:-0}" != 0 ]; then
  getent group "$HOST_GID" >/dev/null || groupadd -g "$HOST_GID" "$HOST_USER"
  useradd -M -d /tmp -u "$HOST_UID" -g "$HOST_GID" "$HOST_USER"
fi
groupadd -g 2000 mushinshare
useradd -M -d /tmp -u 2001 -g 2000 mushin1
useradd -M -d /tmp -u 2002 -g 2000 mushin2

runuser -u munge -- /usr/sbin/munged

if [ "$role" = ctl ]; then
  mariadb-install-db --user=mysql >/dev/null
  runuser -u mysql -- /usr/sbin/mariadbd >/var/log/slurm/mariadb.log 2>&1 &
  for _ in $(seq 60); do mariadb -e 'select 1' >/dev/null 2>&1 && break; sleep 1; done
  mariadb -e "CREATE DATABASE slurm_acct_db;
    CREATE USER 'slurm'@'localhost' IDENTIFIED BY 'slurm-ci';
    GRANT ALL ON slurm_acct_db.* TO 'slurm'@'localhost'; FLUSH PRIVILEGES;"
  /usr/sbin/slurmdbd
  for _ in $(seq 60); do sacctmgr -n list cluster >/dev/null 2>&1 && break; sleep 1; done
  sacctmgr -i add cluster ci >/dev/null
  /usr/sbin/slurmctld
  for _ in $(seq 60); do scontrol ping >/dev/null 2>&1 && break; sleep 1; done
  # AccountingStorageEnforce=associations: a user submits only under an
  # account. The tests' user is an administrator: they requeue jobs and
  # take nodes down.
  sacctmgr -i add account ci Description=ci Organization=ci >/dev/null
  sacctmgr -i add user root Account=ci >/dev/null
  if [ "${HOST_UID:-0}" != 0 ]; then
    sacctmgr -i add user "$HOST_USER" Account=ci AdminLevel=Admin >/dev/null
  fi
else
  /usr/sbin/slurmd
fi
echo "node.sh: $role up"
exec sleep infinity
