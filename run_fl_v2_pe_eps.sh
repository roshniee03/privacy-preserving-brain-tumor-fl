#!/bin/bash
# Pilot: frozen backbone + per-example clipping (microbatch 1), sigma for eps=4.5 (12 rounds).
# Usage: ROUNDS=2 MB=1 ./run_fl_v2_pe.sh
export DP_FREEZE_BACKBONE=1
set -e
set -o pipefail
cd ~/thesis-project
source venv/bin/activate

ROUNDS=${ROUNDS:-2}
MB=${MB:-1}
EPS=${EPS:-4.5}
DATA=data_prepared_fl_v2
NAME=pe_eps${EPS}_mb${MB}

[ -d checkpoints ] && mv checkpoints checkpoints_before_v2pe_$(date +%s)
cp train_config.py train_config_before_pe.py
trap 'cp train_config_before_pe.py train_config.py' EXIT
sed -i 's/^BATCH_SIZE = [0-9]*/BATCH_SIZE = 256/' train_config.py
sed -i "s/^MICROBATCH_SIZE = [0-9]*/MICROBATCH_SIZE = $MB/" train_config.py

solve_sigma () {
python - "$1" 2>/dev/null <<'EOF'
import sys
from dp_sgd import compute_epsilon
t = float(sys.argv[1]); N, B, E, R = 1116, 256, 8, 12
def eps(s):
    r = compute_epsilon(N, B, s, E * R, 1e-5)
    return r[0] if isinstance(r, tuple) else r
lo, hi = 0.3, 10.0
for _ in range(60):
    m = (lo + hi) / 2
    if eps(m) > t: lo = m
    else: hi = m
print(round(hi, 3))
EOF
}

SIG=$(solve_sigma ${EPS})
echo "sigma=$SIG  microbatch=$MB  rounds=$ROUNDS"
sed -i "s/^DP_NOISE_MULTIPLIER = [0-9.]*/DP_NOISE_MULTIPLIER = $SIG/" train_config.py
grep -n "^BATCH_SIZE\|^MICROBATCH_SIZE\|^DP_NOISE_MULTIPLIER" train_config.py
unset USE_DP
mkdir checkpoints
echo "=== $(date) START $NAME"
python run_fl_simulation.py --rounds $ROUNDS --data_root $DATA \
    --backup_dir /mnt/e/result_v2pe_$NAME 2>&1 | tee fl_v2pe_$NAME.log
mv checkpoints ckpt_v2pe_$NAME
: > eval_v2pe_$NAME.txt
for f in $(ls ckpt_v2pe_$NAME/round_*.weights.h5 | sort); do
  echo "== $f ==" >> eval_v2pe_$NAME.txt
  python eval_fl_on_balanced_test.py --checkpoint "$f" 2>/dev/null | grep "accuracy=" >> eval_v2pe_$NAME.txt || true
done
LAST=$(ls ckpt_v2pe_$NAME/round_*.weights.h5 | sort | tail -n 1)
python eval_fl_external.py --checkpoint "$LAST" 2>/dev/null > eval_v2pe_${NAME}_external.txt || true
echo "=== $(date) END $NAME"
