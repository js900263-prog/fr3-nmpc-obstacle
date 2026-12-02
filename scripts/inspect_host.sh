#!/usr/bin/env bash
set -eu

printf 'Host: %s\n' "$(hostname)"
printf 'Kernel: %s\n' "$(uname -r)"

if [[ -r /etc/os-release ]]; then
  sed -n 's/^PRETTY_NAME=/OS: /p' /etc/os-release
fi

if [[ -r /sys/kernel/realtime ]]; then
  printf 'Kernel realtime flag: %s\n' "$(cat /sys/kernel/realtime)"
else
  printf 'Kernel realtime flag: unavailable\n'
fi

printf 'Realtime priority limit: %s\n' "$(ulimit -r)"
printf 'Locked memory limit (KiB): %s\n' "$(ulimit -l)"

for program in git gh cmake g++ python3 echo_robot_state joint_impedance_control; do
  if program_path=$(command -v "$program"); then
    printf '%s: %s\n' "$program" "$program_path"
  else
    printf '%s: unavailable\n' "$program"
  fi
done

if command -v dpkg-query >/dev/null; then
  dpkg-query -W -f='${Package} ${Version}\n' libfranka 2>/dev/null ||
    printf 'libfranka package: unavailable (source installs checked separately)\n'
fi

if command -v ldconfig >/dev/null; then
  ldconfig -p 2>/dev/null | awk '/libfranka\.so/ {print}'
fi
