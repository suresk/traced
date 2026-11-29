"""Loads GPT-2 (124M) from its published weight file into the GPT class of gpt.py.

Get the file once (548 MB):

    curl -L -o weights/gpt2.safetensors \\
        https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors
"""
from safetensors.torch import load_file

from gpt import GPT

# @listing loader
RENAME = {"ln_1": "ln1", "ln_2": "ln2", "attn.c_attn": "attn.qkv",
          "attn.c_proj": "attn.proj", "mlp.c_fc": "fc", "mlp.c_proj": "proj"}


def load_gpt2(path="weights/gpt2.safetensors"):
    theirs = load_file(path)
    ours = {"tok.weight": theirs["wte.weight"], "pos.weight": theirs["wpe.weight"],
            "ln.weight": theirs["ln_f.weight"], "ln.bias": theirs["ln_f.bias"]}
    for i in range(12):
        for old, new in RENAME.items():
            weight = theirs[f"h.{i}.{old}.weight"]
            if weight.dim() == 2:  # GPT-2 stores linear weights as [in, out]
                weight = weight.T
            ours[f"blocks.{i}.{new}.weight"] = weight
            ours[f"blocks.{i}.{new}.bias"] = theirs[f"h.{i}.{old}.bias"]
    model = GPT(vocab=50257, width=768, layers=12, heads=12, context=1024)
    model.load_state_dict(ours)
    return model.eval()
# @end
