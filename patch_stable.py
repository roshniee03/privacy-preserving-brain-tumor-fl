src = open("dp_sgd.py").read()

# module-level settings (env-overridable)
if "_CLIP = float" not in src:
    src = src.replace(
        "import os as _os\n",
        "import os as _os\n"
        "_CLIP = float(_os.environ.get('NONDP_CLIP', '5.0'))\n"
        "_SCALE = float(_os.environ.get('NONDP_SCALE', '0.3'))\n", 1)

old = (
    "            grads = tape.gradient(loss, self.model.trainable_variables)\n"
    "            self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))\n"
    "            return loss\n"
)
assert old in src, "non-DP branch not found"
new = (
    "            grads = tape.gradient(loss, self.model.trainable_variables)\n"
    "            grads = [tf.zeros_like(v) if g is None else g\n"
    "                     for g, v in zip(grads, self.model.trainable_variables)]\n"
    "            gnorm = tf.linalg.global_norm(grads)\n"
    "            ok = tf.math.is_finite(gnorm) & tf.math.is_finite(loss)\n"
    "            grads, _ = tf.clip_by_global_norm(grads, _CLIP)\n"
    "            grads = [tf.where(ok, g * _SCALE, tf.zeros_like(g)) for g in grads]\n"
    "            self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))\n"
    "            return loss\n"
)
src = src.replace(old, new, 1)
open("dp_sgd.py", "w").write(src)
print("Patched OK")
