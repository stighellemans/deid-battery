#!/usr/bin/env bash
# Run only on a trusted local copy inside the authorised VM.
set -euo pipefail
umask 077
ulimit -c 0
cd -- "$(dirname -- "$0")"
if [[ ! -d deid_battery && -d ../deid_battery ]]; then cd ..; fi
cd -P -- "$PWD"
case "${1:-check}" in
  check|saved|counts|curve|full|prepare|pack|combine) mode="${1:-check}" ;;
  *) echo "Gebruik bash scripts/study_terminal.sh check, saved, counts, curve, full, prepare, pack of combine."; exit 2 ;;
esac
site="${DEID_SITE:-hospital}"
case "$site" in
  hospital) root="${DEID_ROOT:-$HOME/Desktop/admin/deid-battery}" ;;
  primary-care) root="${DEID_ROOT:-$HOME/Desktop/deid-battery}" ;;
  synthetic) root="${DEID_ROOT:?Stel DEID_ROOT in op de synthetische testmap.}" ;;
  *) echo "Onbekende testset."; exit 2 ;;
esac
tables=0
case "$mode" in
  prepare|pack|combine) tables=1 ;;
esac
reuse=()
if [[ "$mode" == full && $# == 2 && "$2" == /* ]]; then
  reuse=(--reuse-curve "$2")
elif [[ $tables == 0 && $# -gt 1 ]]; then
  echo "Alleen full accepteert een absoluut pad naar een voltooide drempelproef."
  exit 2
fi
if [[ $tables == 0 && "$root" != /* ]]; then
  echo "Gebruik één opdracht en een absoluut pad in DEID_ROOT."
  exit 2
fi
if [[ $tables == 0 && ! -d "$root" ]]; then echo "Bronmap ontbreekt. Controleer DEID_ROOT."; exit 2; fi
py="${DEID_PYTHON:-$root/.venv/bin/python}"
if [[ ! -x "$py" && -z "${DEID_PYTHON:-}" ]]; then py="$(command -v python3 || true)"; fi
if [[ "$py" != /* || ! -x "$py" ]]; then echo "Controleer DEID_PYTHON."; exit 2; fi
assets="${DEID_ASSETS:-$HOME/meddeid-uza-assets}"
if [[ -f "$assets/SHA256SUMS" && ( "$mode" == full || "$mode" == curve || "$mode" == check ) ]]; then
  if command -v sha256sum >/dev/null; then tool=(sha256sum); else tool=(shasum -a 256); fi
  if ! (cd "$assets" && "${tool[@]}" -c SHA256SUMS) >/dev/null 2>&1; then
    echo "Pakketcontrole mislukt. Gebruik een nieuwe, volledig uitgepakte kopie."
    exit 2
  fi
fi
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD"
if [[ -d "$PWD/../deid-schema/src/deid_schema" && ! -d "$PWD/deid_schema" ]]; then
  schema="$PWD/../deid-schema"
  if [[ "$(git -C "$schema" rev-parse HEAD 2>/dev/null)" != cfa99eb04e7884a13e05df27f942fa03855f4209 ]] || [[ -n "$(git -C "$schema" status --porcelain -- src/deid_schema)" ]]; then
    echo "De aangrenzende schemaversie wijkt af. Gebruik een aparte schone werkmap."
    exit 2
  fi
  export PYTHONPATH="$PWD:$schema/src"
fi
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
if ! "$py" -c 'import sys; assert sys.version_info >= (3,10); import numpy, yaml, deid_schema.taxonomy' >/dev/null 2>&1; then
  echo "Controleer DEID_PYTHON, Python 3.10+, NumPy en PyYAML."
  exit 2
fi
if [[ $tables == 1 ]]; then exec "$py" -m deid_battery.study_return "$@"; fi
if [[ -d "$assets/robbert-config" ]]; then DEID_ENCODER="${DEID_ENCODER:-$assets/robbert-config}"; fi
if [[ -f "$assets/matched.pt" ]]; then DEID_MATCHED="${DEID_MATCHED:-$assets/matched.pt}"; fi
args=(--site "$site" --root "$root")
if [[ ${#reuse[@]} -gt 0 ]]; then args+=("${reuse[@]}"); fi
if [[ -n "${DEID_ENCODER:-}" ]]; then args+=(--encoder "$DEID_ENCODER"); fi
if [[ -n "${DEID_MATCHED:-}" ]]; then args+=(--matched "$DEID_MATCHED"); fi
exec "$py" -m deid_battery.study_terminal "$mode" "${args[@]}"
