import re

src = open("dp_sgd.py").read()

# 1. import os
if "import os as _os" not in src:
    src = "import os as _os\n" + src

# 2. new constructor argument
old = "learning_rate=0.01, microbatch_size=1, class_weights=None):"
assert old in src, "constructor signature not found"
src = src.replace(old, "learning_rate=0.01, microbatch_size=1, class_weights=None,\n                 use_dp=None):")

# 3. use_dp flag + optimizer choice
old = "        self.optimizer = tf.keras.optimizers.SGD(learning_rate=learning_rate)\n"
assert old in src, "optimizer line not found"
new = (
    "        if use_dp is None:\n"
    "            use_dp = _os.environ.get('USE_DP', '1') == '1'\n"
    "        self.use_dp = use_dp\n"
    "        if self.use_dp:\n"
    "            self.optimizer = tf.keras.optimizers.SGD(learning_rate=learning_rate)\n"
    "        else:\n"
    "            self.optimizer = tf.keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)\n"
)
src = src.replace(old, new)

# 4. non-DP branch in train_step
old = "    def train_step(self, x_batch, y_batch):\n"
assert old in src, "train_step not found"
new = (
    old +
    "        if not self.use_dp:\n"
    "            with tf.GradientTape() as tape:\n"
    "                preds = self.model(x_batch, training=True)\n"
    "                per_ex = tf.keras.losses.sparse_categorical_crossentropy(y_batch, preds)\n"
    "                if self.class_weights is not None:\n"
    "                    per_ex = per_ex * tf.gather(self.class_weights, tf.cast(y_batch, tf.int32))\n"
    "                loss = tf.reduce_mean(per_ex)\n"
    "            grads = tape.gradient(loss, self.model.trainable_variables)\n"
    "            self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))\n"
    "            return loss\n"
)
src = src.replace(old, new, 1)

open("dp_sgd.py", "w").write(src)
print("Patched dp_sgd.py OK")
