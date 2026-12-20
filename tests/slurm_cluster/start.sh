#!/bin/bash
# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
#
# Start a single-node SLURM cluster with accounting on this machine, for the
# tests marked `slurm_cluster` (CI's `slurm-cluster` job runs it on an Ubuntu
# 24.04 runner). Run as root, through sudo where the tests run as another
# user, after
#   apt-get install slurm-wlm slurmdbd munge mariadb-server
# It starts each daemon itself, none that is running already, so it needs no
# systemd (slurmd does on a cgroup v2 machine: see the workflow). The
# cluster's users are root and the user who ran sudo, an administrator, as
# the tests requeue jobs and take the node down.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
host=$(hostname -s)
user=${SUDO_USER:-root}

# The daemons find each other by this name.
getent hosts "$host" >/dev/null || echo "127.0.0.1 $host" >>/etc/hosts

# The configs name this machine: slurmd registers under its host name.
sed "s/@HOST@/$host/g" "$here/slurm.conf" >/etc/slurm/slurm.conf
sed "s/@HOST@/$host/g" "$here/slurmdbd.conf" >/etc/slurm/slurmdbd.conf
chown slurm:slurm /etc/slurm/slurm.conf /etc/slurm/slurmdbd.conf
chmod 644 /etc/slurm/slurm.conf
chmod 600 /etc/slurm/slurmdbd.conf

mkdir -p /var/spool/slurmctld /var/spool/slurmd /var/log/slurm /run/munge /run/mysqld
chown slurm:slurm /var/spool/slurmctld /var/log/slurm
chown munge:munge /run/munge
chown mysql:mysql /run/mysqld

# munge's package writes its key when installed; make one if it did not.
if [ ! -s /etc/munge/munge.key ]; then
  mungekey --create --keyfile /etc/munge/munge.key
  chown munge:munge /etc/munge/munge.key
  chmod 400 /etc/munge/munge.key
fi
pgrep -x munged >/dev/null || runuser -u munge -- /usr/sbin/munged

# The accounting database.
if [ ! -d /var/lib/mysql/mysql ]; then
  mariadb-install-db --user=mysql >/dev/null
fi
if ! pgrep -x mariadbd >/dev/null; then
  # Its own session: it outlives the shell that starts it (a CI step).
  setsid runuser -u mysql -- /usr/sbin/mariadbd \
    >/var/log/slurm/mariadb.log 2>&1 </dev/null &
fi
for _ in $(seq 60); do mariadb -e 'select 1' >/dev/null 2>&1 && break; sleep 1; done
# ALTER as well as CREATE: a user left by another setup keeps its password.
mariadb -e "CREATE DATABASE IF NOT EXISTS slurm_acct_db;
  CREATE USER IF NOT EXISTS 'slurm'@'localhost' IDENTIFIED BY 'slurm-ci';
  ALTER USER 'slurm'@'localhost' IDENTIFIED BY 'slurm-ci';
  GRANT ALL ON slurm_acct_db.* TO 'slurm'@'localhost'; FLUSH PRIVILEGES;"

pgrep -x slurmdbd >/dev/null || /usr/sbin/slurmdbd
answers=false
for _ in $(seq 60); do
  if sacctmgr -n list cluster >/dev/null 2>&1; then answers=true; break; fi
  sleep 1
done
if [ "$answers" != true ]; then
  echo "start.sh: slurmdbd never answered" >&2
  tail -n 20 /var/log/slurm/slurmdbd.log >&2 || true
  exit 1
fi
sacctmgr -i add cluster ci >/dev/null 2>&1 || true

pgrep -x slurmctld >/dev/null || /usr/sbin/slurmctld
pgrep -x slurmd >/dev/null || /usr/sbin/slurmd
idle=false
for _ in $(seq 60); do
  if sinfo -h -o %T 2>/dev/null | grep -qx idle; then idle=true; break; fi
  sleep 1
done
# AccountingStorageEnforce=associations: a user submits only under an account.
# (Each add fails when it was made by an earlier start.)
sacctmgr -i add account ci Description=ci Organization=ci >/dev/null 2>&1 || true
sacctmgr -i add user root Account=ci >/dev/null 2>&1 || true
sacctmgr -i add user "$user" Account=ci AdminLevel=Admin >/dev/null 2>&1 || true
sinfo
if [ "$idle" != true ]; then
  echo "start.sh: the node never came up idle" >&2
  tail -n 50 /var/log/slurm/slurmctld.log /var/log/slurm/slurmd.log >&2 || true
  exit 1
fi
# The association must reach the controller before the user's job runs.
for _ in $(seq 30); do
  if runuser -u "$user" -- sbatch --chdir=/tmp --wrap true -o /dev/null --wait >/dev/null 2>&1; then
    echo "start.sh: the cluster runs jobs"
    exit 0
  fi
  sleep 1
done
echo "start.sh: a test job did not run" >&2
exit 1
