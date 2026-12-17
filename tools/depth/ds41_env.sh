# source from anywhere: DS4.1 box env on this tree (reuses a built extension .so next to the package)
export EXL3_VENV=./ds41_work/v15g/run/engine/.venv
export EXL3_ROCM_SDK=$EXL3_VENV/lib/python3.12/site-packages/_rocm_sdk_devel
D="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$D"; source tools/strix_halo/env.sh >/dev/null 2>&1
export PATH=$EXL3_VENV/bin:$PATH PYTHONPATH=$D:./ds41_work/ds41box/pylib
unset CUDA_VISIBLE_DEVICES
# HIP_VISIBLE_DEVICES wins when set; otherwise the shared picker (tools/ds41/pick_hip_gpu.sh) picks the gfx1151 iGPU
# (torch device order flips across reboots: never hardcode an index). DS41_PICK_GPU=<picker.py> overrides the search.
source "$D/tools/ds41/pick_hip_gpu.sh" "$D" || { return 6 2>/dev/null || exit 6; }
