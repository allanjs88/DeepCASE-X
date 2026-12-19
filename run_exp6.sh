#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root="$PWD/data/processed/exp6-full-20261217"
auth="$PWD/../DeepCASE/example/data/lanl/auth.txt"
mkdir -p "$root"
case "${1:-status}" in
  start)
    for id in A B C; do
      unit="deepcase-exp6${id,,}"
      if systemctl --user is-active --quiet "$unit"; then continue; fi
      systemd-run --user --collect --unit="$unit" --working-directory="$PWD" \
        --property=Nice=10 --property="StandardOutput=append:$root/$id.log" \
        --property=StandardError=inherit --setenv="PYTHONPATH=$PWD/deepcase/src" \
        --setenv=OMP_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 \
        "$PWD/.venv/bin/python" -u -m deepcase_x.exp6 --variant "$id" \
        --auth "$auth" --output "$root" --epochs 10 --workers 2 --batch-size 1024
    done ;;
  stop)
    for id in a b c; do
      if systemctl --user is-active --quiet "deepcase-exp6$id"; then systemctl --user stop "deepcase-exp6$id"; fi
    done ;;
  status)
    for id in A B C; do
      printf '\nEXP-6%s ' "$id"
      systemctl --user is-active "deepcase-exp6${id,,}" || true
      if [[ -f "$root/$id.log" ]]; then tail -3 "$root/$id.log"; fi
    done
    df -h "$root" ;;
  *) echo 'Usage: bash run_exp6.sh start|status|stop' >&2; exit 2 ;;
esac
