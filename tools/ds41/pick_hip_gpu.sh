# Shared GPU picker of the ds41 env scripts: set HIP_VISIBLE_DEVICES to the gfx1151 iGPU unless the caller already set
# it (torch device order flips across reboots: never hardcode an index). Usage: source pick_hip_gpu.sh <repo-root>.
# DS41_PICK_GPU=<picker.py> overrides the search; a picker failure returns 6 (the caller must propagate it).
_root=${1:-}
if [ "${HIP_VISIBLE_DEVICES+set}" != set ]; then
  _pick=${DS41_PICK_GPU:-}
  for _c in "$_root/../bin/pick_gpu.py" /home/m/engines/pick_gpu.py; do
    [ -n "$_pick" ] && break
    [ -f "$_c" ] && _pick=$_c
  done
  if [ -n "$_pick" ]; then
    _dev=$(python "$_pick" gfx1151) || { echo "ds41: pick_gpu.py gfx1151 failed; set HIP_VISIBLE_DEVICES" >&2; return 6 2>/dev/null || exit 6; }
    export HIP_VISIBLE_DEVICES=$_dev
  else
    echo "ds41: warning: no pick_gpu.py; defaulting HIP_VISIBLE_DEVICES=0 (set DS41_PICK_GPU or HIP_VISIBLE_DEVICES)" >&2
    export HIP_VISIBLE_DEVICES=0
  fi
fi
unset _root _pick _c _dev
