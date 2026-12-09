import json, re

idx = json.load(open("fl_xai_indices.json"))
W = '__import__("pathlib").Path("ckpt_runD_nodp_10/round_009.weights.h5")'

for src, dst in (("run_xai_on_confusions.py", "run_xai_federated.py"),
                 ("build_final_xai_panels.py", "build_xai_panels_federated.py")):
    s = open(src).read()
    s = s.replace('Path("xai_outputs")', 'Path("xai_outputs_fl")')
    s = s.replace('BUILDERS["resnet50_cbam"]()', 'build_hybridneuro()')
    s = s.replace('RESULTS / "resnet50_cbam_keras.weights.h5"', W)
    s = re.sub(r"(?m)^sample_idx = .*$", f"sample_idx = {idx}", s)
    s = "from model import build_hybridneuro\n" + s
    open(dst, "w").write(s)
    print("wrote", dst)
