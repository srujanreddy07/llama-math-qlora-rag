"""Convert the PEFT LoRA adapter (q/k/v/o, r=16, alpha=32) to mlx-lm format."""
import json, sys, re
from pathlib import Path
import numpy as np, mlx.core as mx
from safetensors import safe_open
src, dst = Path(sys.argv[1]), Path(sys.argv[2]); dst.mkdir(parents=True, exist_ok=True)
cfg = json.load(open(src / "adapter_config.json"))
f = safe_open(str(src / "adapter_model.safetensors"), "np")
out = {}
for k in f.keys():
    m = re.match(r"base_model\.model\.(model\.layers\.\d+\.self_attn\.[qkvo]_proj)\.lora_([AB])\.weight", k)
    assert m, k
    w = f.get_tensor(k).astype(np.float32).T   # PEFT stores [out,in]; MLX wants x @ a @ b
    out[f"{m.group(1)}.lora_{m.group(2).lower()}"] = mx.array(w)
mx.save_safetensors(str(dst / "adapters.safetensors"), out)
json.dump({"fine_tune_type": "lora", "num_layers": 28,
           "lora_parameters": {"rank": cfg["r"], "scale": cfg["lora_alpha"] / cfg["r"], "dropout": 0.0,
                               "keys": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]}},
          open(dst / "adapter_config.json", "w"), indent=2)
print(len(out), "tensors ->", dst)
