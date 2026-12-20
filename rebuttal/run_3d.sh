#!/usr/bin/env bash
# =============================================================================
# Reconstruction of 3D turbulent compressible flow (PDEBench 3D CFD).
#
#   bash rebuttal/run_3d.sh <MACHINE> inspect          # print file structure (CPU, seconds)
#   bash rebuttal/run_3d.sh <MACHINE> nophys           # TRIDENT + classical baselines
#   bash rebuttal/run_3d.sh <MACHINE> senseiver
#   bash rebuttal/run_3d.sh <MACHINE> anp
#
# Optional environment overrides (defaults in brackets):
#   F3D     file name   [3D_CFD_Turb_M1.0_Eta1e-08_Zeta1e-08_periodic_Train.hdf5]
#   SUB     spatial stride [2]  (64^3 -> 32^3; use 4 for the 128^3 "Rand" file)
#   SUBT    time stride    [4]  (snapshots counted back from the last step)
#   N3D     number of 3D fields [2400]
#   STEPS3D training steps [40000]     BATCH3D batch size [8]
# =============================================================================
set -euo pipefail
MACHINE="${1:?usage: run_3d.sh <MACHINE> <inspect|nophys|senseiver|anp>}"
WHAT="${2:?usage: run_3d.sh <MACHINE> <inspect|nophys|senseiver|anp>}"
[[ "$MACHINE" =~ ^[A-Za-z0-9]+$ ]] || { echo "MACHINE must be letters/digits only"; exit 2; }
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
F3D="${F3D:-3D_CFD_Turb_M1.0_Eta1e-08_Zeta1e-08_periodic_Train.hdf5}"
SUB="${SUB:-2}"; SUBT="${SUBT:-4}"; N3D="${N3D:-2400}"
STEPS3D="${STEPS3D:-40000}"; BATCH3D="${BATCH3D:-8}"
PYTHON_BIN="$(command -v python)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
mkdir -p "$ROOT/logs" "$ROOT/extra_data/3d_cfd"

src=""
for cand in "$ROOT/DATA/pdebench_extra/$F3D" "$ROOT/DATA/$F3D" "$ROOT/extra_data/downloads/$F3D"; do
  [ -f "$cand" ] && { src="$cand"; break; }
done
[ -n "$src" ] || { echo "[abort] $F3D not found in DATA/pdebench_extra, DATA or extra_data/downloads"; exit 1; }
D3="$ROOT/extra_data/3d_cfd"
ln -sfn "$src" "$D3/$F3D"
echo "[$(date '+%F %T')] using $src  ($(du -h "$src" | cut -f1))"

if [ "$WHAT" = inspect ]; then
  "$PYTHON_BIN" - "$src" <<'PY'
import sys, h5py
with h5py.File(sys.argv[1], "r") as f:
    for k in f.keys():
        d = f[k]
        print(f"  {k:16s} shape={getattr(d,'shape',None)} dtype={getattr(d,'dtype',None)} chunks={getattr(d,'chunks',None)}")
PY
  exit 0
fi

"$PYTHON_BIN" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" \
  || { echo "[abort] CUDA not available"; exit 1; }
case "$WHAT" in
  nophys)            BL="";               M="nophys" ;;
  senseiver|anp)     BL="--no_baselines"; M="$WHAT" ;;
  *) echo "unknown method $WHAT"; exit 2 ;;
esac
TAG="rb_3d_${M}_${MACHINE}"
LOG="$ROOT/logs/${TAG}_$(date +%Y%m%d_%H%M%S).out"
echo "[$(date '+%F %T')] START $TAG  log=$LOG"
set +e
"$PYTHON_BIN" -u Experiments/run_reconstruction.py --pde cfdtemp3d --data_dir "$D3" \
  --n "$N3D" --sub "$SUB" --sub_t "$SUBT" --steps "$STEPS3D" --batch "$BATCH3D" \
  --n_sensors 200 --eval_sensors 50 100 200 400 --seeds 0 1 2 \
  --methods $M $BL --no_pinn --refine_steps 0 --arch ip --tag "$TAG" > "$LOG" 2>&1 < /dev/null
rc=$?
set -e
st=OK; [ $rc -ne 0 ] && st=FAIL
grep -qE "Traceback|out of memory|OutOfMemoryError|\[abort\]" "$LOG" && st=FAIL
echo "[$(date '+%F %T')] END $TAG rc=$rc status=$st"
printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date '+%F %T')" "$MACHINE" "$TAG" "$rc" "$st" "$LOG" >> "$ROOT/logs/rb_manifest_3d_${MACHINE}.tsv"
[ "$st" = OK ]
