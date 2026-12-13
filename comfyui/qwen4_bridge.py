"""ComfyUI node: Qwen4-35B-A3B (on the CPU, through llama.cpp) as the text encoder of Qwen-Image 2.1.

Qwen4 reads the prompt once; the inputs of its layers 8, 16 and 39 are mapped by a small linear adapter
(+ per-token-piece corrections) into what Qwen3-VL-8B would have given the Qwen-Image 2.1 DiT.
Text-to-image only (no reference images). Neither model is modified.

Install: copy this file to ComfyUI/custom_nodes/, put adapter .pt files into ComfyUI/models/qwen4_bridge/
(or set QWEN4_BRIDGE_DIR) and set:
  QWEN4_STATES_BIN  path to the llama-qwen4-states binary (see llama.cpp/qwen4-states in this repo)
  QWEN4_GGUF        first shard of Qwen4-35B-A3B GGUF (the adapters were fitted on unsloth UD-IQ4_XS)
  QWEN4_ENGRAM      optional: Qwen4 Engram file (passed as --ple), as used for fitting
  QWEN4_THREADS     optional, default 6
Use the two CONDITIONING outputs instead of the ones from the stock Qwen-Image text encoder node.
"""
import os, struct, subprocess, tempfile
import numpy as np
import torch

TEMPLATE = ("<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
            "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n")
LAYERS = "8,16,39"
WIDTH = 2048          # Qwen4-35B-A3B hidden size


def adapter_dir():
    d = os.environ.get("QWEN4_BRIDGE_DIR")
    if d:
        return d
    try:
        import folder_paths
        return os.path.join(folder_paths.models_dir, "qwen4_bridge")
    except ImportError:
        return "qwen4_bridge"


def qwen4_states(texts):
    """[(pieces from the user turn on, x[n, 3*2048])] for each text; Qwen4 runs on the CPU."""
    exe, gguf = os.environ.get("QWEN4_STATES_BIN"), os.environ.get("QWEN4_GGUF")
    if not exe or not gguf:
        raise RuntimeError("Set QWEN4_STATES_BIN and QWEN4_GGUF (see the node docstring).")
    with tempfile.TemporaryDirectory() as d:
        inp, out = os.path.join(d, "in.txt"), os.path.join(d, "out.bin")
        with open(inp, "w", encoding="utf-8") as f:
            for t in texts:
                f.write(TEMPLATE.format(t).replace("\\", "\\\\").replace("\n", "\\n") + "\n")
        cmd = [exe, "-m", gguf, "-ngl", "0", "-c", "2048", "-b", "2048", "-ub", "2048",
               "-t", os.environ.get("QWEN4_THREADS", "6")]
        if os.environ.get("QWEN4_ENGRAM"):
            cmd += ["--ple", os.environ["QWEN4_ENGRAM"]]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", QS_NOEMB="1", QS_LAYERS=LAYERS, QS_IN=inp, QS_OUT=out)
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            raise RuntimeError("llama-qwen4-states failed: " + r.stderr[-800:])
        res = []
        with open(out, "rb") as f:
            for _ in texts:
                n = struct.unpack("<i", f.read(4))[0]
                f.read(4 * n)                                            # token ids
                lens = np.frombuffer(f.read(4 * n), dtype=np.int32)
                raw = f.read(int(lens.sum()))
                pcs, o = [], 0
                for L in lens:
                    pcs.append(raw[o:o + L]); o += L
                xs = [np.frombuffer(f.read(2 * n * WIDTH), dtype=np.float16).reshape(n, WIDTH) for _ in LAYERS.split(",")]
                x = np.concatenate(xs, axis=1).astype(np.float32)
                st = [i for i, p in enumerate(pcs) if p == b"<|im_start|>"][1]   # Qwen-Image keeps the user turn on
                res.append((pcs[st:], x[st:]))
        return res


def apply_adapter(m, pieces, states):
    x = torch.from_numpy(states)
    if m["normalize"]:
        x = torch.nn.functional.normalize(x.reshape(len(x), 3, WIDTH), dim=2).flatten(1)
    y = x @ m["W"] + m["offset"]
    ids = {p: j for j, p in enumerate(m["vocab"])}
    for i, p in enumerate(pieces):
        if p in ids:
            y[i] += m["bias"][ids[p]]
    if not torch.isfinite(y).all():
        raise ValueError("non-finite conditioning")
    return y


def encode(prompt, negative, adapter_path):
    texts = [prompt.strip() or " ", negative.strip() or " "]
    if any("<|" in t or "\x00" in t for t in texts):
        raise ValueError("plain text only, no chat control tokens")
    rows = qwen4_states(texts)
    m = torch.load(adapter_path, weights_only=True, map_location="cpu", mmap=True)
    out = []
    for text, (pieces, states) in zip(texts, rows):
        if b"".join(pieces[3:-5]) != text.encode():
            raise ValueError("Qwen4 did not read the whole prompt")
        out.append([[apply_adapter(m, pieces, states)[None], {"pooled_output": None}]])
    return tuple(out)


class TextEncodeQwen4Bridge:
    @classmethod
    def INPUT_TYPES(cls):
        d = adapter_dir()
        files = sorted(f for f in os.listdir(d) if f.endswith(".pt")) if os.path.isdir(d) else []
        return {"required": {
            "prompt": ("STRING", {"multiline": True, "dynamicPrompts": True}),
            "negative_prompt": ("STRING", {"multiline": True, "dynamicPrompts": True}),
            "adapter": (files or ["(put adapters into models/qwen4_bridge)"],),
        }}

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING")
    RETURN_NAMES = ("positive", "negative")
    FUNCTION = "run"
    CATEGORY = "conditioning/qwen image"

    def run(self, prompt, negative_prompt, adapter):
        return encode(prompt, negative_prompt, os.path.join(adapter_dir(), adapter))


NODE_CLASS_MAPPINGS = {"TextEncodeQwen4Bridge": TextEncodeQwen4Bridge}
NODE_DISPLAY_NAME_MAPPINGS = {"TextEncodeQwen4Bridge": "Text Encode Qwen4 → Qwen-Image 2.1 (bridge)"}
