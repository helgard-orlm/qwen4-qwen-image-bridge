# open real prompts from DiffusionDB 2M (CC0). Filter: prompt_nsfw<0.05, image_nsfw<0.2, 40-700 chars, plain text,
# comfy weight syntax removed, dedup, <=2 prompts per user. 4000 train + 300 val, seed 6693.
import re, json, random, pyarrow.parquet as pq
t = pq.read_table("metadata.parquet", columns=["prompt", "user_name", "prompt_nsfw", "image_nsfw"]).to_pylist()
random.seed(6693); random.shuffle(t)
seen, per, out = set(), {}, []
for r in t:
    p = r["prompt"] or ""
    if r["prompt_nsfw"] is None or r["prompt_nsfw"] >= 0.05 or (r["image_nsfw"] or 0) >= 0.2: continue
    p = re.sub(r":\s*[0-9.]+", "", p).replace("(", "").replace(")", "").replace("[", "").replace("]", "").replace("{", "").replace("}", "")
    p = re.sub(r"\s+", " ", p).strip(" ,")
    if not 40 <= len(p) <= 700 or "<" in p or "|" in p or "\\\\" in p or not p.isprintable(): continue
    k = p.lower()
    if k in seen or per.get(r["user_name"], 0) >= 2: continue
    seen.add(k); per[r["user_name"]] = per.get(r["user_name"], 0) + 1; out.append(p)
    if len(out) >= 4300: break
json.dump({"train": out[:4000], "val": out[4000:]}, open("ddb.json", "w"), ensure_ascii=False, indent=0)
print(len(out), "users", len(per)); [print("-", x[:160]) for x in out[:8]]
