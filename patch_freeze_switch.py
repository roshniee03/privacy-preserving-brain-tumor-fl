src = open("model.py").read()
old = 'or layer.name.startswith("conv5_block3")):'
assert old in src, "pattern not found in model.py"
new = ('or layer.name.startswith("conv5_block3")) '
       'and __import__("os").environ.get("DP_FREEZE_BACKBONE", "0") != "1":')
src = src.replace(old, new, 1)
open("model.py", "w").write(src)
print("Patched model.py OK")
