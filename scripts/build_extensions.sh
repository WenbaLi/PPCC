#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-${ROOT_DIR}/../.venv/lee_pointattn_chamfer/bin/python}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"

export CUDA_HOME
export TORCH_CUDA_ARCH_LIST
export PATH="${CUDA_HOME}/bin:${PATH}"

echo "python: ${PYTHON}"
"${PYTHON}" - <<'PY'
import torch
print("torch:", torch.__version__, "cuda build:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
PY

for ext in \
  chamfer_dist \
  cubic_feature_sampling \
  gridding \
  gridding_loss
do
  echo
  echo "==> build extensions/${ext}"
  (
    cd "${ROOT_DIR}/extensions/${ext}"
    rm -rf build *.egg-info
    "${PYTHON}" setup.py build_ext --inplace
  )
done

echo
echo "==> install third_party/pointnet2_ops_lib"
(
  cd "${ROOT_DIR}/third_party/pointnet2_ops_lib"
  rm -rf build *.egg-info
  "${PYTHON}" -m pip install --no-build-isolation --no-deps -e .
)

cat <<'MSG'

Local extensions and pointnet2_ops were built for this environment.

MSG
