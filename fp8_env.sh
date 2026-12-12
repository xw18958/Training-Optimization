# Source this: environment for the FP8 study (GPU chosen per command via CUDA_VISIBLE_DEVICES).
# Set WORK_DIR (this repository), VENV (Python environment) and DATA_DIR (Qwen checkpoint + text) first.
cd "${WORK_DIR:?set WORK_DIR to this repository}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD/sota-deps/tmp/flash-replay.2oKzsD:$PWD/upstream:$PWD/sota-deps/python"
export TMPDIR="$PWD/sota-deps/tmp" TRITON_CACHE_DIR="$PWD/sota-deps/tmp/triton" XDG_CACHE_HOME="$PWD/sota-deps/tmp"
export PYTHONUNBUFFERED=1
py="${VENV:?set VENV to your Python environment}/bin/python"
DATA="${DATA_DIR:?set DATA_DIR to the folder with the Qwen checkpoint, config, tokenizer and text}"
