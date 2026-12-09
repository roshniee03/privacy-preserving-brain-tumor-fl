import os
import sys
import time

os.environ["DP_FREEZE_BACKBONE"] = "1"

import tensorflow as tf
from model import build_hybridneuro
from dp_sgd import DPSGDTrainer

mb = int(sys.argv[1])
model = build_hybridneuro()
tr = DPSGDTrainer(model, l2_norm_clip=1.0, noise_multiplier=5.009,
                  learning_rate=0.01, microbatch_size=mb, use_dp=True)
x = tf.random.uniform((256, 224, 224, 3))
y = tf.random.uniform((256,), maxval=4, dtype=tf.int32)
try:
    t0 = time.time()
    float(tr.train_step(x, y))
    first = time.time() - t0
    t0 = time.time()
    for _ in range(3):
        float(tr.train_step(x, y))
    steady = (time.time() - t0) / 3
    peak = tf.config.experimental.get_memory_info("GPU:0")["peak"] / 1e9
    print(f"MB={mb} first_step={first:.1f}s steady_step={steady:.2f}s peak_gpu={peak:.1f}GB")
except tf.errors.ResourceExhaustedError:
    print(f"MB={mb} OUT OF MEMORY")
