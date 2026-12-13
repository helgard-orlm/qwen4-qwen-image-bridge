# Qwen-Image 2.1 targets (Qwen3-VL-8B int8, exactly the ComfyUI TextEncodeQwenImage21 path) in BATCHES.
# Causal model + right padding with attention mask => real tokens see the same context as one-by-one.
# usage: enc_batch.py PROMPTS_JSON KEY OUT.pt [--bs 32] [--check N]   (--check compares N prompts with the one-by-one path)
import sys, os, json, time, argparse, torch
ap = argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('key'); ap.add_argument('out')
ap.add_argument('--bs', type=int, default=32); ap.add_argument('--check', type=int, default=0); a = ap.parse_args()
a.out = os.path.abspath(a.out)
P = [p for p in json.load(open(a.src))[a.key] if '(' not in p and ')' not in p]  # comfy reads (word:1.2) as weights
CD = os.path.expanduser(os.environ.get('COMFYUI_DIR', '~/ComfyUI'))
sys.path.insert(0, CD); os.chdir(CD)
import folder_paths, utils.extra_config as ec
ec.load_extra_path_config('extra_model_paths.yaml')
import comfy.sd, comfy.model_management as mm
from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
enc = folder_paths.get_full_path('text_encoders', os.environ.get('ENC', 'qwen3vl_8b_int8_convrot.safetensors'))
clip = comfy.sd.load_clip(ckpt_paths=[enc], embedding_directory=None, clip_type=comfy.sd.CLIPType.QWEN_IMAGE)
tk = clip.tokenizer.qwen3vl_8b.tokenizer
bd = {v: k for k, v in bytes_to_unicode().items()}
def piece(i):
    t = tk.convert_ids_to_tokens(int(i))
    if t in tk.all_special_tokens or t.startswith('<|'): return t.encode()
    return bytes(bd[c] for c in t)
inner = getattr(clip.cond_stage_model, clip.cond_stage_model.clip)
torch.set_grad_enabled(False)
def batch(ps):
    ids = [[t[0] for t in clip.tokenize(p)['qwen3vl_8b'][0]] for p in ps]
    clip.load_model(); clip.cond_stage_model.set_clip_options({'execution_device': clip.patcher.load_device})
    L = max(map(len, ids))
    padded = [row + [151643] * (L - len(row)) for row in ids]   # right pad = <|endoftext|>; comfy masks it (eos)
    with mm.cuda_device_context(clip.patcher.load_device):
        z = inner.encode(padded)[0]
    res = []
    for k, row in enumerate(ids):
        st = [i for i, t in enumerate(row) if t == 151644][1]
        kept = row[st:]
        res.append({'prompt': ps[k], 'ids': kept, 'pieces': [piece(i) for i in kept],
                    'x': z[k, st:len(row)].to(torch.float16).cpu()})
    return res
if a.check:
    t0 = time.time(); one = [clip.encode_from_tokens_scheduled(clip.tokenize(p))[0][0][0].float().cpu() for p in P[:a.check]]; t1 = time.time()
    b = batch(P[:a.check]); t2 = time.time()
    cos = [torch.nn.functional.cosine_similarity(o, r['x'].float(), dim=1).min().item() for o, r in zip(one, b)]
    same = all(o.shape == r['x'].shape for o, r in zip(one, b))
    mx = max((o - r['x'].float()).abs().max().item() for o, r in zip(one, b))
    print(f'CHECK n={a.check} shapes_equal={same} min_cos={min(cos):.6f} max_abs={mx:.4f} one-by-one {t1-t0:.1f}s batch {t2-t1:.1f}s', flush=True)
    sys.exit()
out = []; t0 = time.time()
for i in range(0, len(P), a.bs):
    out += batch(P[i:i + a.bs])
    if (i // a.bs) % 10 == 0: print(len(out), f'{time.time()-t0:.0f}s', flush=True)
torch.save(out, a.out); print('DONE', len(out), f'{time.time()-t0:.0f}s', flush=True)
