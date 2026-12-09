#!/bin/bash
# Clean federated runs: no-DP, DP eps=4.5, DP eps=8 on data_prepared_fl_v2.
set -e
set -o pipefail
cd ~/thesis-project
source venv/bin/activate

ROUNDS=12
DATA=data_prepared_fl_v2

[ -d checkpoints ] && mv checkpoints checkpoints_before_v2_$(date +%s)
cp train_config.py train_config_before_v2.py
sed -i 's/^BATCH_SIZE = [0-9]*/BATCH_SIZE = 256/' train_config.py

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

run_one () {
  name=$1; sigma=$2; usedp=$3
  echo "=== $(date) START $name  sigma=$sigma  USE_DP=$usedp"
  sed -i "s/^DP_NOISE_MULTIPLIER = [0-9.]*/DP_NOISE_MULTIPLIER = $sigma/" train_config.py
  grep -n "^BATCH_SIZE\|^DP_NOISE_MULTIPLIER" train_config.py
  if [ "$usedp" = "0" ]; then export USE_DP=0; else unset USE_DP; fi
  mkdir checkpoints
  python run_fl_simulation.py --rounds $ROUNDS --data_root $DATA \
      --backup_dir /mnt/e/result_v2_$name 2>&1 | tee fl_v2_$name.log
  mv checkpoints ckpt_v2_$name
  : > eval_v2_$name.txt
  for f in $(ls ckpt_v2_$name/round_*.weights.h5 | sort); do
    echo "== $f ==" >> eval_v2_$name.txt
    python eval_fl_on_balanced_test.py --checkpoint "$f" 2>/dev/null | grep "accuracy=" >> eval_v2_$name.txt || true
  done
  python eval_fl_external.py --checkpoint ckpt_v2_$name/round_012.weights.h5 2>/dev/null > eval_v2_${name}_external.txt || true
  echo "=== $(date) END $name"
}

SIG45=$(solve_sigma 4.5)
SIG8=$(solve_sigma 8.0)
echo "sigma for eps=4.5: $SIG45    sigma for eps=8: $SIG8"

run_one nodp 0.0 0
run_one dp_eps4.5 $SIG45 1
run_one dp_eps8 $SIG8 1

cp train_config_before_v2.py train_config.py
echo "ALL DONE $(date)"
