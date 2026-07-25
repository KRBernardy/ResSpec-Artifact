#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${ARTIFACT_VENV:-$ROOT/.artifact-venv}"
MODE="ae"
EXPECT_VALUE=0
for ARG in "$@"; do
  if [[ "$EXPECT_VALUE" == "1" ]]; then
    EXPECT_VALUE=0
    continue
  fi
  case "$ARG" in
    --output-dir|--asset-root|--devices|--acceptance-tolerance|--acceptance-standard-errors)
      EXPECT_VALUE=1
      ;;
    --output-dir=*|--asset-root=*|--devices=*|--acceptance-tolerance=*|--acceptance-standard-errors=*|--clean)
      ;;
    -h|--help)
      MODE="help"
      break
      ;;
    ae|full|replay|figures|validate|dry-run|smoke|retrain)
      MODE="$ARG"
      break
      ;;
  esac
done

if [[ "$MODE" == "help" ]]; then
  cat <<'EOF'
Usage: ./artifact/run.sh [MODE] [OPTIONS]

Modes:
  ae        Reproduce the headline GPU result, figures, and tables (default)
  replay    Regenerate figures and tables from packaged raw measurements
  validate  Validate the artifact and run calculator tests
  full      Run the optional 76-job GPU workflow
  smoke     Run the short GPU simulator probe
  dry-run   Emit reconstructed GPU commands without running them
  figures   Redraw figures from checked-in result data
  retrain   Optionally rebuild a checkpoint from pinned public model/data inputs

Use "./artifact/run.sh retrain --help" for public-input training options.
EOF
  exit 0
fi

if [[ -n "${ARTIFACT_PYTHON:-}" ]]; then
  PYTHON="$ARTIFACT_PYTHON"
elif command -v python3.12 >/dev/null 2>&1; then
  PYTHON="python3.12"
elif command -v python3.11 >/dev/null 2>&1; then
  PYTHON="python3.11"
else
  PYTHON="python3"
fi

"$PYTHON" - <<'PY'
import sys
if not ((3, 11) <= sys.version_info[:2] < (3, 13)):
    raise SystemExit(
        "ResSpec artifact requires Python 3.11 or 3.12; set ARTIFACT_PYTHON "
        "to a compatible interpreter"
    )
PY

if [[ ! -x "$VENV/bin/python" ]]; then
  "$PYTHON" -m venv "$VENV"
fi

"$VENV/bin/python" - <<'PY'
import sys
if not ((3, 11) <= sys.version_info[:2] < (3, 13)):
    raise SystemExit(
        "The existing artifact venv does not use Python 3.11/3.12. Remove it "
        "or choose another ARTIFACT_VENV."
    )
PY

if [[ "${ARTIFACT_SKIP_INSTALL:-0}" != "1" ]]; then
  "$VENV/bin/python" -m pip install --disable-pip-version-check --quiet \
    -r "$ROOT/artifact/requirements.txt"
  "$VENV/bin/python" -m pip install --disable-pip-version-check --quiet \
    -e "$ROOT/artifact/src/selfspec-calculator"
fi

if [[ "$MODE" == "ae" || "$MODE" == "full" || "$MODE" == "smoke" || "$MODE" == "retrain" ]]; then
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ae/full/smoke/retrain mode requires an NVIDIA CUDA host (nvidia-smi not found)" >&2
    exit 2
  fi
  GPU_PYTHON="${RESSPEC_GPU_PYTHON:-$VENV/bin/python}"
  if [[ "${ARTIFACT_SKIP_INSTALL:-0}" != "1" ]]; then
    if [[ -z "${RESSPEC_GPU_PYTHON:-}" ]] && ! "$GPU_PYTHON" -c 'import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)' 2>/dev/null; then
      "$GPU_PYTHON" -m pip install --disable-pip-version-check --quiet \
        torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
    fi
    "$GPU_PYTHON" -m pip install --disable-pip-version-check --quiet \
      -r "$ROOT/artifact/requirements-gpu.txt"
  fi
  "$GPU_PYTHON" - <<'PY'
import sys
try:
    import torch
    import blobfile
    import huggingface_hub
    import transformers
    import pandas
    import pyarrow
    import safetensors
    import sentencepiece
    import tiktoken
except ImportError as exc:
    raise SystemExit(
        "ae/full/smoke/retrain mode is missing a GPU dependency: " + str(exc) + ". "
        "Allow artifact/run.sh to install dependencies, or set RESSPEC_GPU_PYTHON "
        "to a prepared environment (paper: Python 3.12.7 + torch 2.6.0+cu124)."
    ) from exc
if not torch.cuda.is_available():
    raise SystemExit("ae/full/smoke/retrain mode requires at least one CUDA GPU")
print(f"GPU runtime: Python {sys.version.split()[0]}, torch {torch.__version__}, {torch.cuda.device_count()} GPU(s)")
PY
  export RESSPEC_GPU_PYTHON="$GPU_PYTHON"
fi

if [[ "$MODE" == "retrain" ]]; then
  exec "$GPU_PYTHON" "$ROOT/artifact/public_retrain.py" "$@"
fi

exec "$VENV/bin/python" "$ROOT/artifact/reproduce.py" "$@"
