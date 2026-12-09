#!/bin/bash
# No-noise FL rounds 9-16, then DP runs sigma=1.5 (5 rounds) and sigma=2.0 (8 rounds).
# Every saved round of every run is evaluated on the balanced test set.
set -e
set -o pipefail
cd ~/thesis-project
source venv/bin/activate

set_sigma () {
  sed -i "s/^DP_NOISE_MULTIPLIER = [0-9.]*/DP_NOISE_MULTIPLIER = $1/" train_config.py
  grep -n "^DP_NOISE_MULTIPLIER" train_config.py
}

eval_run () {
  : > "$2"
  for f in $(ls $1/round_*.weights.h5 | sort); do
    echo "== $f ==" >> "$2"
    python eval_fl_on_balanced_test.py --checkpoint "$f" 2>/dev/null | grep "accuracy=" >> "$2" || true
  done
}

# ---- Run A2: no noise, continue rounds 9-16 ----
set_sigma 0.0
cp -r checkpoints backup_runA_8rounds_noDP
python run_fl_simulation.py --rounds 8 --resume --start_round 9 --backup_dir /mnt/e/result_runA2_noDP 2>&1 | tee runA2_noDP.log
mv checkpoints ckpt_runA_noDP
eval_run ckpt_runA_noDP eval_runA_noDP.txt

# ---- Run B: sigma 1.5, 5 rounds ----
set_sigma 1.5
mkdir checkpoints
python run_fl_simulation.py --rounds 5 --backup_dir /mnt/e/result_runB_s1.5 2>&1 | tee runB_s1.5.log
mv checkpoints ckpt_runB_s1.5
eval_run ckpt_runB_s1.5 eval_runB_s1.5.txt

# ---- Run C: sigma 2.0, 8 rounds ----
set_sigma 2.0
mkdir checkpoints
python run_fl_simulation.py --rounds 8 --backup_dir /mnt/e/result_runC_s2.0 2>&1 | tee runC_s2.0.log
mv checkpoints ckpt_runC_s2.0
eval_run ckpt_runC_s2.0 eval_runC_s2.0.txt

set_sigma 1.0
echo "ALL DONE"
