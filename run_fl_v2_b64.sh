#!/bin/bash
# No-DP federated baseline at batch 64 (original configuration), clean clients.
set -e
set -o pipefail
cd ~/thesis-project
source venv/bin/activate
name=nodp_b64
cp train_config.py train_config_before_b64.py
sed -i 's/^BATCH_SIZE = [0-9]*/BATCH_SIZE = 64/' train_config.py
sed -i 's/^DP_NOISE_MULTIPLIER = [0-9.]*/DP_NOISE_MULTIPLIER = 0.0/' train_config.py
grep -n "^BATCH_SIZE\|^DP_NOISE_MULTIPLIER" train_config.py
export USE_DP=0
[ -d checkpoints ] && mv checkpoints checkpoints_before_b64_$(date +%s)
mkdir checkpoints
echo "=== $(date) START $name"
python run_fl_simulation.py --rounds 20 --data_root data_prepared_fl_v2 \
    --backup_dir /mnt/e/result_v2_$name 2>&1 | tee fl_v2_$name.log
mv checkpoints ckpt_v2_$name
: > eval_v2_$name.txt
for f in $(ls ckpt_v2_$name/round_*.weights.h5 | sort); do
  echo "== $f ==" >> eval_v2_$name.txt
  python eval_fl_on_balanced_test.py --checkpoint "$f" 2>/dev/null | grep "accuracy=" >> eval_v2_$name.txt || true
done
python eval_fl_external.py --checkpoint ckpt_v2_$name/round_020.weights.h5 2>/dev/null > eval_v2_${name}_external.txt || true
cp train_config_before_b64.py train_config.py
echo "=== $(date) END $name"
