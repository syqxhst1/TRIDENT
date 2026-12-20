#!/usr/bin/env bash
# =============================================================================
# TRIDENT training and diagnostic jobs
#
#   bash rebuttal/run_rebuttal.sh <MACHINE> <group> [<group> ...]
#
#   MACHINE : short tag written into every experiment tag and log name,
#             any local label (letters/digits only)
#   groups  : preflight verify datacheck bench uq refine rho fire
#             norm covseed ops blA blB download md5extra pde2rho pde2cov gateoff
#
# Conventions:
#   * code in $ROOT, data in $ROOT/DATA (read-only), results in $ROOT/runs
#   * single GPU: CUDA_VISIBLE_DEVICES=0, jobs run SEQUENTIALLY
#   * CUDA is checked before every GPU job; a job that fails is recorded and the
#     queue continues with the next job (never silently)
#   * every job writes its own log in $ROOT/logs and one line to
#     $ROOT/logs/rb_manifest_<MACHINE>.tsv : time, machine, job, rc, status, run dir, log
#   * checkpoints are referenced by FULL path (no "latest run" guessing)
# =============================================================================
set -euo pipefail

MACHINE="${1:?usage: run_rebuttal.sh <MACHINE> <group> [...]}"; shift
[[ "$MACHINE" =~ ^[A-Za-z0-9]+$ ]] || { echo "MACHINE must be letters/digits only"; exit 2; }
[ $# -ge 1 ] || { echo "no group given"; exit 2; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
E="$ROOT/runs"
DATA="$ROOT/DATA"
LOGDIR="$ROOT/logs"
OUT="$E/rebuttal_$MACHINE"                 # eval-only outputs (json) of this machine
MANIFEST="$LOGDIR/rb_manifest_${MACHINE}.tsv"
cd "$ROOT"
mkdir -p "$LOGDIR" "$OUT"
PYTHON_BIN="$(command -v python)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"

# ---- defaults for fresh training; override CK_* for other runs ---------------
CK_ADV765="${CK_ADV765:-$E/recon_adv1d_sxphys_adv_n1000/run1/model_nophys.pt}"
CK_ADV190="${CK_ADV190:-$E/recon_adv1d_sxphys_adv_n250/run1/model_nophys.pt}"
CK_DARCY="${CK_DARCY:-$E/recon_darcy2d_seed_darcy_s2234/run1/model_nophys.pt}"
CK_RD_1234="${CK_RD_1234:-$E/recon_reacdiff1d_reseed_reacdiff1d_s1234/run1/model_nophys.pt}"
CK_RD_2234="${CK_RD_2234:-$E/recon_reacdiff1d_reseed_reacdiff1d_s2234/run1/model_nophys.pt}"
CK_RD_3234="${CK_RD_3234:-$E/recon_reacdiff1d_reseed_reacdiff1d_s3234/run1/model_nophys.pt}"
CK_SWE_1234="${CK_SWE_1234:-$E/recon_swe2d_reseed_swe2d_s1234/run1/model_nophys.pt}"
CK_SWE_2234="${CK_SWE_2234:-$E/recon_swe2d_reseed_swe2d_s2234/run1/model_nophys.pt}"
CK_SWE_3234="${CK_SWE_3234:-$E/recon_swe2d_reseed_swe2d_s3234/run1/model_nophys.pt}"
CK_ERA5_1234="${CK_ERA5_1234:-$E/recon_temp2d_reseed_temp2d_s1234/run1/model_nophys.pt}"
CK_ERA5_2234="${CK_ERA5_2234:-$E/recon_temp2d_reseed_temp2d_s2234/run1/model_nophys.pt}"
CK_ERA5_3234="${CK_ERA5_3234:-$E/recon_temp2d_reseed_temp2d_s3234/run1/model_nophys.pt}"
CK_FIRE_1234="${CK_FIRE_1234:-$E/recon_firetemp2d_seed_fire_s1234/run1/model_nophys.pt}"
CK_FIRE_2234="${CK_FIRE_2234:-$E/recon_firetemp2d_seed_fire_s2234/run1/model_nophys.pt}"
CK_FIRE_3234="${CK_FIRE_3234:-$E/recon_firetemp2d_seed_fire_s3234/run1/model_nophys.pt}"
CK_CFD="${CK_CFD:-$E/recon_cfdtemp2d_bigtable_cfdtemp2d/run1/model_nophys.pt}"

# ---- dataset flags (grid Q / train-split size are checked) -------------------
ADV765="--pde adv1d --n 1000 --sub 4"            # Q=13056 train=765
ADV190="--pde adv1d --n 250 --sub 4"             # Q=13056 train=190
ADVMAIN="--pde adv1d --n 8000 --sub 4"           # Q=13056 train=6120
DARCY="--pde darcy2d --n 8000 --sub 2"           # Q=4096  train=6120
REACDIFF="--pde reacdiff1d --n 8000 --sub 4"     # Q=6656  train=6120
SWE="--pde swe2d --n 800 --sub 4"                # Q=26624 train=612
ERA5="--pde temp2d --n 8000 --sub 1"             # Q=39621 train=6120
FIRE="--pde firetemp2d --n 6500 --sub_x 4 --sub_y 1 --sub_t 3"   # Q=26635 train=5054
CFD="--pde cfdtemp2d --n 800 --sub 4"            # Q=6144  train=612
BURGERS="--pde burgers1d --n 8000 --sub 4"       # Q=13056 train=6120
RE="Experiments/rebuttal_eval.py"
RR="Experiments/run_reconstruction.py"

# ---- helpers -----------------------------------------------------------------
ts () { date '+%F %T'; }
cuda_ok () { "$PYTHON_BIN" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1; }

# run_job <name> <gpu|cpu> <python args...>
run_job () {
  local name="$1" kind="$2"; shift 2
  local log="$LOGDIR/rb_${name}_${MACHINE}_$(date +%Y%m%d_%H%M%S)_$$.out"
  echo "[$(ts)] START $name  log=$log"
  if [ "$kind" = gpu ] && ! cuda_ok; then
    echo "[$(ts)] SKIP  $name : CUDA not available"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(ts)" "$MACHINE" "$name" "-" "CUDA_FAIL" "-" "$log" >> "$MANIFEST"
    return 0
  fi
  set +e
  "$PYTHON_BIN" -u "$@" > "$log" 2>&1 < /dev/null
  local rc=$?
  set -e
  local rundir status=OK
  rundir=$(grep -m1 -o "this run is being saved under .*" "$log" 2>/dev/null | sed 's/this run is being saved under //' || true)
  [ -z "$rundir" ] && rundir=$(grep -o "wrote .*\.json" "$log" 2>/dev/null | tail -1 | sed 's/wrote //' || true)
  [ "$rc" -ne 0 ] && status=FAIL
  if grep -qE "Traceback|out of memory|OutOfMemoryError|\[abort\]" "$log" 2>/dev/null; then status=FAIL; fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(ts)" "$MACHINE" "$name" "$rc" "$status" "${rundir:--}" "$log" >> "$MANIFEST"
  echo "[$(ts)] END   $name rc=$rc status=$status out=${rundir:--}"
}

need () { for f in "$@"; do [ -f "$f" ] || { echo "[$(ts)] MISSING checkpoint $f -> group skipped"; return 1; }; done; }

verify_one () {  # ckpt expectedQ expectedTrain
  local ck="$1" q="$2" tr="$3" d log
  d=$(dirname "$ck"); log="$d/train.log"
  if [ ! -f "$ck" ]; then printf 'MISS  %s\n' "$ck"; return; fi
  local ok=OK
  grep -q "grid Q=$q " "$log" 2>/dev/null || ok="BAD_Q"
  grep -q "train=$tr " "$log" 2>/dev/null || ok="${ok}/BAD_TRAIN"
  grep -q "RECONSTRUCTION SUMMARY" "$log" 2>/dev/null || ok="${ok}/NO_SUMMARY"
  grep -q "Traceback" "$log" 2>/dev/null && ok="${ok}/TRACEBACK"
  printf '%-22s %s\n' "$ok" "$ck"
}

# =============================================================================
for G in "$@"; do
echo "=================== [$(ts)] $MACHINE : group $G ==================="
case "$G" in

preflight)
  nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv || true
  df -h "$ROOT" "$E" || true
  "$PYTHON_BIN" -c "import torch; assert torch.cuda.is_available(), 'GPU不可用'; print(torch.__version__, torch.cuda.get_device_name(0))"
  grep -c "phys_norm" tridentlib/engine.py | sed 's/^/rebuttal-code markers (expect >=6): /'
  ;;

verify)
  verify_one "$CK_ADV765" 13056 765;  verify_one "$CK_ADV190" 13056 190
  verify_one "$CK_DARCY" 4096 6120
  for s in 1234 2234 3234; do
    v="CK_RD_$s";   verify_one "${!v}" 6656 6120
    v="CK_SWE_$s";  verify_one "${!v}" 26624 612
    v="CK_ERA5_$s"; verify_one "${!v}" 39621 6120
    v="CK_FIRE_$s"; verify_one "${!v}" 26635 5054
  done
  verify_one "$CK_CFD" 6144 612
  ;;

datacheck)
  ls -la "$DATA" | grep -iE "burgers|advection|diff-sorp|diff_sorp|reacdiff|cfd|darcy|rdb|\.nc" || true
  ;;

# ----------------------------------------------------------------
bench)
  for D in "$DARCY" "$ADVMAIN" "$REACDIFF" "$SWE" "$ERA5" "$FIRE" "$CFD"; do
    pde=$(echo $D | awk '{print $2}')
    run_job "bench_${pde}" gpu $RE bench $D --archs ip senseiver anp base fno vcnn \
        --n_sensors 100 --batch 16 --out_dir "$OUT/bench"
  done ;;

# ----------------------------------------------------------------
uq)
  need "$CK_ADV765" "$CK_ADV190" && {
    run_job uq_adv765 gpu $RE uq $ADV765 --expect_Q 13056 --expect_train 765 --ckpt "$CK_ADV765" \
        --sensors 25 50 100 200 --refine_steps 5 --holdout 0 --out_dir "$OUT/uq" --tag N765
    run_job uq_adv190 gpu $RE uq $ADV190 --expect_Q 13056 --expect_train 190 --ckpt "$CK_ADV190" \
        --sensors 25 50 100 200 --refine_steps 5 --holdout 0 --out_dir "$OUT/uq" --tag N190; }
  need "$CK_DARCY" && run_job uq_darcy gpu $RE uq $DARCY --expect_Q 4096 --expect_train 6120 \
        --ckpt "$CK_DARCY" --sensors 25 50 100 --out_dir "$OUT/uq" --tag s2234
  need "$CK_CFD" && run_job uq_cfd gpu $RE uq $CFD --expect_Q 6144 --expect_train 612 \
        --ckpt "$CK_CFD" --sensors 5 25 50 100 --out_dir "$OUT/uq" --tag big
  for s in 1234 2234 3234; do
    v="CK_RD_$s";   need "${!v}" && run_job uq_rd_s$s   gpu $RE uq $REACDIFF --expect_Q 6656  --expect_train 6120 --ckpt "${!v}" --sensors 5 25 50 100  --out_dir "$OUT/uq" --tag s$s
    v="CK_SWE_$s";  need "${!v}" && run_job uq_swe_s$s  gpu $RE uq $SWE      --expect_Q 26624 --expect_train 612  --ckpt "${!v}" --sensors 5 25 50 100  --out_dir "$OUT/uq" --tag s$s
    v="CK_ERA5_$s"; need "${!v}" && run_job uq_era5_s$s gpu $RE uq $ERA5     --expect_Q 39621 --expect_train 6120 --ckpt "${!v}" --sensors 5 25 50 100  --out_dir "$OUT/uq" --tag s$s
    v="CK_FIRE_$s"; need "${!v}" && run_job uq_fire_s$s gpu $RE uq $FIRE     --expect_Q 26635 --expect_train 5054 --ckpt "${!v}" --sensors 20 50 100 200 --out_dir "$OUT/uq" --tag s$s
  done ;;

# ----------------------------------------------------------------
refine)
  need "$CK_ADV765" && run_job refine_adv765 gpu $RE refine $ADV765 --expect_Q 13056 --expect_train 765 \
      --ckpt "$CK_ADV765" --sensors 50 200 --fields 30 --tols 0 0.05 0.2 --steps_list 2 10 20 \
      --noise 0.01 0.05 --perturb 0 0.01 0.05 0.2 0.5 --out_dir "$OUT/refine" --tag N765
  need "$CK_ADV190" && run_job refine_adv190 gpu $RE refine $ADV190 --expect_Q 13056 --expect_train 190 \
      --ckpt "$CK_ADV190" --sensors 50 200 --fields 30 --tols 0 0.05 0.2 --steps_list 2 10 20 \
      --noise 0.01 0.05 --perturb 0 0.01 0.05 0.2 0.5 --out_dir "$OUT/refine" --tag N190
  ;;

# ----------------------------------------------------------------
rho)
  run_job rho_adv  cpu $RE rho $ADVMAIN  --subs 2 4 8 --fields 200 --out_dir "$OUT/rho"
  run_job rho_rd   cpu $RE rho $REACDIFF --subs 2 4 8 --fields 200 --out_dir "$OUT/rho"
  run_job rho_darcy cpu $RE rho $DARCY   --subs 1 2 4 --fields 200 --out_dir "$OUT/rho"
  if ls "$DATA" | grep -q "1D_Burgers_Sols_Nu0.001"; then
    run_job rho_burgers cpu $RE rho $BURGERS --subs 2 4 8 --fields 200 --out_dir "$OUT/rho"
  fi
  run_job rho_adv_perturb cpu $RE rho $ADVMAIN --subs 4 --fields 200 --perturb 0 0.01 0.05 0.2 0.5 \
      --out_dir "$OUT/rho" --tag perturb
  ;;

# ----------------------------------------------------------------
fire)
  for s in 1234 2234 3234; do
    v="CK_FIRE_$s"
    need "${!v}" && run_job fire_s$s gpu Experiments/analyze_fire.py --load_model "${!v}" \
        --eval_sensors 20 50 100 200 --out "$OUT/fire_percase_s$s.json"
  done ;;

# ----------------------------------------------------------------
norm)
  C="--batch 32 --holdout 0 --steps 40000 --ft_steps 20000 --n_sensors 100 --eval_sensors 25 50 100 200 --seeds 0 1 2 --arch ip --no_baselines --no_pinn --accept_margin 0"
  need "$CK_ADV765" "$CK_ADV190" || continue
  for N in 765 190; do
    if [ $N = 765 ]; then F="$ADV765"; CK="$CK_ADV765"; else F="$ADV190"; CK="$CK_ADV190"; fi
    run_job norm_fixed_N$N gpu $RR $F $C --load_nophys "$CK" --methods nophys wsft nullspace \
        --phys_norm fixed --w_phys 1 --refine_steps 5 --tag rb_norm_fixed_N${N}_${MACHINE}
    run_job norm_fixed_lr1e5_N$N gpu $RR $F $C --load_nophys "$CK" --methods nophys nullspace \
        --phys_norm fixed --ft_lr 1e-5 --refine_steps 0 --tag rb_norm_fixedlr1e5_N${N}_${MACHINE}
  done
  for W in 0.001 0.01 0.1 1; do
    run_job norm_none_w${W}_N765 gpu $RR $ADV765 $C --load_nophys "$CK_ADV765" --methods nophys naive \
        --phys_norm none --w_phys $W --refine_steps 0 --tag rb_norm_none_w${W}_N765_${MACHINE}
  done
  for W in 0.01 0.1; do
    run_job norm_none_w${W}_N190 gpu $RR $ADV190 $C --load_nophys "$CK_ADV190" --methods nophys naive \
        --phys_norm none --w_phys $W --refine_steps 0 --tag rb_norm_none_w${W}_N190_${MACHINE}
  done ;;

# ----------------------------------------------------------------
covseed)
  C="--batch 32 --holdout 0 --refine_steps 5 --steps 40000 --ft_steps 20000 --n_sensors 100 --eval_sensors 25 50 100 200 --seeds 0 1 2 --arch ip --no_baselines --no_pinn --accept_margin 0"
  for S in 2234 3234; do
    run_job cov_N765_s$S gpu $RR $ADV765 $C --methods nophys naive nullspace --train_seed $S --tag rb_cov_N765_s${S}_${MACHINE}
    run_job cov_N190_s$S gpu $RR $ADV190 $C --methods nophys naive nullspace --train_seed $S --tag rb_cov_N190_s${S}_${MACHINE}
  done ;;

# ----------------------------------------------------------------
ops)
  O="--refine_steps 0 --steps ${STEPS_OP:-40000} --seeds 0 1 2 --arch ip --no_baselines --no_pinn"
  DEFAULT_OP="--batch 32 $O"
  need "$CK_DARCY" && run_job ops_darcy gpu $RR $DARCY $DEFAULT_OP --n_sensors 25 --eval_sensors 5 25 50 100 \
      --methods nophys fno pino --load_nophys "$CK_DARCY" --phys_norm none --w_phys 0.1 --tag rb_ops_darcy_${MACHINE}
  need "$CK_RD_1234" && run_job ops_rd gpu $RR $REACDIFF $DEFAULT_OP --n_sensors 50 --eval_sensors 5 25 50 100 \
      --methods nophys fno pino --load_nophys "$CK_RD_1234" --phys_norm none --w_phys 0.1 --tag rb_ops_reacdiff_${MACHINE}
  run_job ops_adv gpu $RR $ADVMAIN $DEFAULT_OP --n_sensors 50 --eval_sensors 5 25 50 100 \
      --methods fno pino --phys_norm none --w_phys 0.1 --tag rb_ops_adv_${MACHINE}
  need "$CK_DARCY" && run_job ops_don_darcy gpu $RR $DARCY $DEFAULT_OP --n_sensors 100 --methods nophys deeponet \
      --load_nophys "$CK_DARCY" --tag rb_ops_deeponet_darcy_${MACHINE}
  need "$CK_RD_1234" && run_job ops_don_rd gpu $RR $REACDIFF $DEFAULT_OP --n_sensors 100 --methods nophys deeponet \
      --load_nophys "$CK_RD_1234" --tag rb_ops_deeponet_reacdiff_${MACHINE}
  run_job ops_don_adv gpu $RR $ADVMAIN $DEFAULT_OP --n_sensors 100 --methods deeponet --tag rb_ops_deeponet_adv_${MACHINE}
  need "$CK_FIRE_1234" && run_job ops_fire gpu $RR $FIRE $DEFAULT_OP --n_sensors 20 --eval_sensors 20 50 100 200 \
      --methods nophys fno --load_nophys "$CK_FIRE_1234" --tag rb_ops_fire_${MACHINE}
  need "$CK_ERA5_1234" && run_job ops_era5 gpu $RR $ERA5 $O --n_sensors 25 --eval_sensors 5 25 50 100 \
      --methods nophys fno --load_nophys "$CK_ERA5_1234" --batch 4 --tag rb_ops_era5_${MACHINE}
  ;;

# ----------------------------------------------------------------
blA)
  M="--batch 32 --refine_steps 0 --steps 80000 --seeds 0 1 2 --arch ip --no_pinn"
  if ls "$DATA" | grep -q "1D_Burgers_Sols_Nu0.001"; then
    for S in 1234 2234 3234; do
      run_job bl_burgers_s$S gpu $RR $BURGERS $M --n_sensors 50 --eval_sensors 5 25 50 100 \
          --methods nophys senseiver anp --train_seed $S --tag rb_seed_burgers_s${S}_${MACHINE}
    done
  else echo "[$(ts)] Burgers Nu0.001 not in $DATA -> Burgers seeds skipped"; fi
  for S in 1234 2234 3234; do
    run_job bl_darcy_s$S gpu $RR $DARCY $M --n_sensors 25 --eval_sensors 5 25 50 100 --no_baselines \
        --methods senseiver anp --train_seed $S --tag rb_seed_darcy_bl_s${S}_${MACHINE}
  done ;;

# ----------------------------------------------------------------
blB)
  M="--batch 32 --refine_steps 0 --steps 80000 --seeds 0 1 2 --arch ip --no_pinn --no_baselines"
  for S in 1234 2234 3234; do
    run_job bl_rd_sens_s$S gpu $RR $REACDIFF $M --n_sensors 50 --eval_sensors 5 25 50 100 \
        --methods senseiver --train_seed $S --tag rb_seed_reacdiff_sens_s${S}_${MACHINE}
    run_job bl_swe_anp_s$S gpu $RR $SWE $M --n_sensors 100 --eval_sensors 5 25 50 100 \
        --methods anp --train_seed $S --tag rb_seed_swe_anp_s${S}_${MACHINE}
    run_job bl_fire_sens_s$S gpu $RR $FIRE $M --n_sensors 20 --eval_sensors 20 50 100 200 \
        --methods senseiver --train_seed $S --tag rb_seed_fire_sens_s${S}_${MACHINE}
  done ;;

# ----------------------------------------------------------------
download)  # CPU/network: official PDEBench files (URLs + MD5 from pdebench_data_urls.csv) -> $ROOT/extra_data/downloads
  DL="$ROOT/extra_data/downloads"; mkdir -p "$DL"
  avail_gb=$(df -BG --output=avail "$DL" | tail -1 | tr -dc '0-9')
  echo "[$(ts)] free space at $DL : ${avail_gb} GB (need ~21 GB)"
  [ "${avail_gb:-0}" -ge 30 ] || { echo "[$(ts)] not enough space -> download skipped"; continue; }
  while read -r fn url md5; do
    [ -z "$fn" ] && continue
    if [ -f "$DL/$fn" ] && [ "$(md5sum "$DL/$fn" | cut -d' ' -f1)" = "$md5" ]; then echo "[$(ts)] have $fn (md5 ok)"; continue; fi
    echo "[$(ts)] downloading $fn"
    set +e; curl -L --fail --retry 5 --retry-delay 10 -C - -o "$DL/$fn.part" "$url"; rc=$?; set -e
    if [ $rc -ne 0 ]; then echo "[$(ts)] FAILED $fn (curl rc=$rc)"; printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(ts)" "$MACHINE" "download_$fn" "$rc" "FAIL" "-" "-" >> "$MANIFEST"; continue; fi
    got=$(md5sum "$DL/$fn.part" | cut -d' ' -f1)
    if [ "$got" = "$md5" ]; then mv "$DL/$fn.part" "$DL/$fn"; st=OK; else st="FAIL_MD5"; fi
    echo "[$(ts)] $fn : $st"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(ts)" "$MACHINE" "download_$fn" "0" "$st" "$DL/$fn" "-" >> "$MANIFEST"
  done <<'LIST'
1D_Burgers_Sols_Nu1.0.hdf5 https://darus.uni-stuttgart.de/api/access/datafile/281365 9021eba35332d127306f11ef84c1a60f
1D_Burgers_Sols_Nu0.1.hdf5 https://darus.uni-stuttgart.de/api/access/datafile/268185 660ba1008d3843bf4e28d2895eb607ce
1D_diff-sorp_NA_NA.h5 https://darus.uni-stuttgart.de/api/access/datafile/133020 9d466d1213065619d087319e16d9a938
LIST
  ;;

md5extra)  # verify files the user put into DATA/pdebench_extra (read-only check)
  while read -r fn md5; do
    p="$DATA/pdebench_extra/$fn"
    if [ ! -f "$p" ]; then echo "MISSING  $fn"; continue; fi
    got=$(md5sum "$p" | cut -d' ' -f1)
    [ "$got" = "$md5" ] && echo "MD5 OK   $fn ($(stat -c %s "$p") bytes)" || echo "MD5 BAD  $fn  got=$got expected=$md5"
  done <<'LIST'
1D_Burgers_Sols_Nu1.0.hdf5 9021eba35332d127306f11ef84c1a60f
1D_Burgers_Sols_Nu0.1.hdf5 660ba1008d3843bf4e28d2895eb607ce
1D_diff-sorp_NA_NA.h5 9d466d1213065619d087319e16d9a938
LIST
  ;;

pde2rho)   # CPU: rho of every candidate file in DATA and extra_data/downloads (own symlink dir each)
  mkdir -p "$ROOT/extra_data"
  for src in "$DATA"/* "$DATA/pdebench_extra"/* "$ROOT/extra_data/downloads"/*; do
    [ -f "$src" ] || continue
    [[ "${src##*/}" =~ ^(1D_Burgers_Sols_Nu|1D_Advection_Sols_beta|1D_diff-sorp|ReacDiff_).*\.h(df)?5$ ]] || continue
    f=$(basename "$src"); base="${f%.*}"; d="$ROOT/extra_data/$base"; mkdir -p "$d"; ln -sfn "$src" "$d/$f"
    case "$f" in
      *Burgers*)   p=burgers1d;;
      *Advection*) p=adv1d;;
      *ReacDiff*)  p=reacdiff1d;;
      *sorp*)      p=diffsorp1d;;
    esac
    run_job "pde2rho_$base" cpu $RE rho --pde $p --n 1000 --data_dir "$d" --subs 4 --orders 2 4 \
        --fields 200 --out_dir "$OUT/pde2rho" --tag "$base"
  done
  grep -h "median=" "$LOGDIR"/rb_pde2rho_*_${MACHINE}_*.out 2>/dev/null || true
  ;;

pde2cov)   # needs PDE2_FILE=<file name in DATA or extra_data/downloads> and PDE2_PDE=<burgers1d|diffsorp1d|adv1d|reacdiff1d>
  : "${PDE2_FILE:?set PDE2_FILE}" "${PDE2_PDE:?set PDE2_PDE}"
  src=""
  for cand in "$DATA/pdebench_extra/$PDE2_FILE" "$DATA/$PDE2_FILE" "$ROOT/extra_data/downloads/$PDE2_FILE"; do
    [ -f "$cand" ] && { src="$cand"; break; }
  done
  [ -n "$src" ] || { echo "[$(ts)] $PDE2_FILE not found in DATA/pdebench_extra, DATA or extra_data/downloads"; continue; }
  base="${PDE2_FILE%.*}"; d="$ROOT/extra_data/$base"; mkdir -p "$d"; ln -sfn "$src" "$d/$PDE2_FILE"
  C="--batch 32 --holdout 0 --pde $PDE2_PDE --sub 4 --steps 40000 --ft_steps 20000 --n_sensors 100 --eval_sensors 25 50 100 200 --seeds 0 1 2 --arch ip --no_baselines --no_pinn --accept_margin 0 --refine_steps 5"
  for N in 1000 250; do
    run_job pde2_${base}_n$N gpu $RR $C --data_dir "$d" --n $N --methods nophys naive nullspace --tag rb_pde2_${base}_n${N}_s1234_${MACHINE}
  done
  for S in 2234 3234; do
    for N in 1000 250; do
      run_job pde2_${base}_n${N}_s$S gpu $RR $C --data_dir "$d" --n $N --methods nophys --train_seed $S \
          --tag rb_pde2_${base}_n${N}_s${S}_${MACHINE}
    done
  done ;;

# ----------------------------------------------------------------
gateoff)   # what would refinement do if the validity gate were ignored? 
  need "$CK_DARCY" && run_job gateoff_darcy gpu $RE refine $DARCY --expect_Q 4096 --expect_train 6120 \
      --ckpt "$CK_DARCY" --sensors 25 100 --fields 30 --tols --steps_list --noise --perturb 0 \
      --out_dir "$OUT/gateoff" --tag darcy
  for s in 1234 2234 3234; do
    v="CK_RD_$s"
    need "${!v}" && run_job gateoff_rd_s$s gpu $RE refine $REACDIFF --expect_Q 6656 --expect_train 6120 \
        --ckpt "${!v}" --sensors 25 100 --fields 30 --tols --steps_list --noise --perturb 0 \
        --out_dir "$OUT/gateoff" --tag rd_s$s
  done ;;

*) echo "unknown group $G" >&2; exit 2 ;;
esac
done
echo "[$(ts)] ALL DONE on $MACHINE. manifest: $MANIFEST"
