# Qwen4 → Qwen-Image 2.1 text-encoder bridge

Use **Qwen4-35B-A3B** (running on the CPU through llama.cpp) as the text encoder of **Qwen-Image 2.1**, instead of its own Qwen3-VL-8B, without retraining either model.

Qwen4 reads the prompt once. The inputs of three of its layers (8, 16, 39) go through a small adapter, which turns them into the vectors Qwen3-VL-8B would have given the Qwen-Image DiT. The adapter is a linear map plus a per-token-piece correction. It is fitted in closed form (ridge regression) and is **not** a LoRA. Neither model's weights are changed.

Why this might interest you:
- one language model can serve several generators: one adapter per generator;
- the whole 8 GB card stays with the DiT, because the encoder runs on the CPU;
- the adapter is built from **summed statistics per data chunk**, so you can add your own prompts to our sums without recomputing anything we already did.

> Status: an experiment that works, not a polished product. Text-to-image only (no reference images, no editing). Measured on one machine.

## Exact models

| Role | Model | File we used |
|---|---|---|
| Source (encoder) | Qwen4-35B-A3B | unsloth `Qwen4-35B-A3B-GGUF`, quant **UD-IQ4_XS** (2 shards) + Engram **Q8_0** (`--ple`) |
| Target (what we imitate) | Qwen-Image 2.1 text encoder = Qwen3-VL-8B-Instruct | Comfy-Org `Qwen-Image-2.1`, `qwen3vl_8b_int8_convrot.safetensors`. The target is its last layer, no final norm, tokens from the user turn on, exactly what ComfyUI's Qwen-Image 2.1 path feeds the DiT |
| Generator | Qwen-Image 2.1 DiT (we tested Turbo int8, 8 steps) | unchanged |

The adapters were fitted on Qwen4 states computed with the experts on the CPU and the rest on the GPU. The ComfyUI node runs Qwen4 fully on the CPU. In an earlier single-layer test, CPU and GPU states of layer 39 agreed with cosine 0.986. The R² numbers below are on the fitting-side states, and the small CPU/GPU gap is not included. Other Qwen4 quants were **not** tested.

## Results

R² is measured on the prompt-word tokens only, against the real Qwen3-VL-8B int8 output. The reference point (R² = 0) is the mean target vector. This measures how closely the vectors are imitated. It is **not** an image-quality score.

| Adapter | real user prompts (DiffusionDB, 300 held out) | 8 hard control prompts | synthetic broad (300) | unseen nouns (94) | a long-descriptive private prompt set (198) |
|---|---|---|---|---|---|
| **open (published)** = broad + extra600 + vib + spread + DiffusionDB 4000 | **0.709** | 0.691 | 0.873 | 0.727 | 0.469 |
| same without DiffusionDB | 0.360 | 0.671 | 0.899 | 0.672 | 0.342 |
| fitted only on the private set (for comparison) | 0.400 | 0.508 | 0.543 | 0.668 | 0.795 |

For reference, the stock Qwen3-VL-8B quantized from int8 to w4a8 scores R² 0.86 against itself on similar text, and its pictures look almost the same. So ~0.86 is roughly "indistinguishable by eye".

What we learned (one run each, treat as direction, not law):
- **Coverage matters most.** Words the adapter never saw get a weak correction. Adding 600 broad prompts lifted the hard control prompts from 0.49 to 0.64 and fixed the sign text "KITE BAKERY" in the image (seed 665).
- **Style matters.** An adapter fitted on short synthetic prompts reaches only 0.36 on real long prompts. Adding 4000 real DiffusionDB prompts brought it to 0.71.
- **One concept from several sides helps, but breadth comes first.** At an equal budget of 400 texts, we compared 80 new nouns × 5 different contexts against 400 nouns × 1 context. In new contexts, R² on the noun itself was 0.84 vs 0.67. Most of the gain is the first exposure: 0.41 → 0.67.
- **More data has a ceiling for a linear adapter.** Each doubling of the data gave +0.05, +0.03, +0.02. On one distribution the limit is about 0.82–0.83. Going beyond it needs a more flexible adapter (e.g. a small network) or training through the generator.

Speed on our machine (RTX 5060 8 GB, 31.8 GB RAM, Turbo 8 steps, 768², without keeping models resident): native encoder **155–159 s** per image, Qwen4 + adapter **86–93 s**. The native encoder and the DiT take turns on the card, while Qwen4 stays on the CPU. With the native models kept resident, native runs ~40 s. We did not measure that mode for Qwen4. RAM: at least 12.6 GB stayed free while both ran.

## Downloads (release assets)

From [Releases](https://github.com/helgard-orlm/qwen4-qwen-image-bridge/releases/latest), with `SHA256SUMS`:

- `qwen4_qwen-image21_open.pt`: the published adapter (open data only).
- `stats_open_total.pt`: the summed statistics of all open chunks the adapter was fitted from. Add your own chunk to it and refit in seconds, without re-encoding our ~9 400 texts.

## Use it in ComfyUI

1. Build `llama-qwen4-states` (below).
2. Copy `comfyui/qwen4_bridge.py` to `ComfyUI/custom_nodes/`, then put the adapter into `ComfyUI/models/qwen4_bridge/`.
3. Set the environment variables `QWEN4_STATES_BIN`, `QWEN4_GGUF` (first shard), `QWEN4_ENGRAM` (Engram file), and optionally `QWEN4_THREADS`.
4. In a Qwen-Image 2.1 workflow, use **Text Encode Qwen4 → Qwen-Image 2.1 (bridge)** instead of the stock text encoder node.

### Build `llama-qwen4-states`

This is a ~80-line llama.cpp example. It writes the inputs of the chosen layers for every token. It uses the stock API `llama_set_embeddings_layer_inp`. Tested with llama.cpp master `8008ace`.

```
cp -r llama.cpp/qwen4-states <llama.cpp>/examples/
echo 'add_subdirectory(qwen4-states)' >> <llama.cpp>/examples/CMakeLists.txt
cmake -B build -DGGML_CUDA=ON && cmake --build build --target llama-qwen4-states -j
```

Input: a text file with one chat-formatted prompt per line, newlines escaped as `\n`. Environment: `QS_IN`, `QS_OUT`, `QS_LAYERS=8,16,39`, `QS_NOEMB=1`. Without `QS_NOEMB=1` it crashes on this model.

## Add your own prompts

```
# 1. targets from the real Qwen3-VL-8B (needs ComfyUI with the Qwen-Image 2.1 encoder; batched, ~8x faster than one by one)
COMFYUI_DIR=~/ComfyUI python tools/encode_targets.py my_prompts.json train q3_mine.pt
# 2. the same texts through Qwen4 (same order)
python tools/make_q4_inputs.py mine          # writes q4in_mine.txt from q3_mine.pt
QS_NOEMB=1 QS_LAYERS=8,16,24,32,39 QS_IN=q4in_mine.txt QS_OUT=q4_mine.bin llama-qwen4-states -m <gguf> --ple <engram> \
    -ngl 99 --cpu-moe -ot per_layer_token_embd=CPU -fa on -c 1024 -b 512 -ub 512
# 3. reduce to sums, then refit together with ours (put stats_open_total.pt into $STATS_DIR as open_total.pt)
python chunks.py build mine q4_mine.bin q3_mine.pt
python chunks.py fit my_adapter.pt open_total mine*2      # *W = weight of a chunk
```

Step 2 writes five layers (8,16,24,32,39) because that is the file layout `bridge.stream` reads; the fit uses 8, 16 and 39.

## Data in this repo

All prompts here are either generated by our scripts or taken from DiffusionDB. No private prompts.
- `prompts/broad.json`: 4000 + 300 synthetic prompts (`make_broad.py`), ~18% Russian/Ukrainian.
- `prompts/extra600.json`: 600 + 60 synthetic prompts (`make_extra600.py`).
- `prompts/vib.json`: the "one concept from several sides" experiment (`make_vib.py`, `fresh_nouns.json` = `nouns.txt` minus words already in the other sets).
- `prompts/diffusiondb_4300.json`: 4000 + 300 real prompts from [DiffusionDB](https://huggingface.co/datasets/poloclub/diffusiondb) 2M (CC0 1.0). Selection: prompt_nsfw < 0.05, image_nsfw < 0.2, 40–700 chars, ComfyUI weight syntax removed, deduplicated, at most 2 per user (`ddb_pick.py`). The texts are real user prompts and may contain artist and celebrity names.

The words of the 8 control prompts (cube, sphere, kite, bakery, newspaper, duck, bathtub, wizard, circus) are kept out of all generated sets on purpose, so the control check stays fair.

## Files

- `bridge.py`: reading the states file, aligning tokens of the two tokenizers by byte spans, and the original in-memory fit.
- `chunks.py`: the same fit from per-chunk sums (`build`, `fit`, `merge`). It matches `bridge.fit` to 1e-4.
- `tools/encode_targets.py`: batched Qwen3-VL-8B targets through ComfyUI. Batched and one-by-one outputs agree to cos 0.999999.
- `tools/make_q4_inputs.py`: Qwen4 input file in the same order as the targets.
- `comfyui/qwen4_bridge.py`: the ComfyUI node.
- `llama.cpp/qwen4-states/`: the state dumper.

## Limitations

- Text-to-image only. Prompts longer than ~2000 tokens, and images as input, are not handled.
- Pairs of tokens are matched by identical byte spans. A few tokens where the two tokenizers split text differently are skipped in training (mostly Cyrillic).
- The visual checks were done on one seed. R² is not image quality. With the published open adapter, the sign test (Turbo, seed 665) reads "KITE BAKEEY". One letter is still wrong, so long exact text is the weak spot.
- One Qwen4 quant and one Qwen3-VL checkpoint. Another quant probably needs its own fit (the sums make that cheap).

## Licenses

- Code: MIT.
- Qwen4-35B-A3B: Apache-2.0, per the unsloth GGUF model card.
- Qwen3-VL-8B and Qwen-Image 2.1: check their own licenses for your use. The adapter is derived from their outputs.
- DiffusionDB: CC0 1.0.

## Credits

The 3-layer adapter with the per-piece correction was designed by Codex (GPT), building on our single-layer experiment, which started from the idea in Hazy Research's *Plato's Key* (mapping states between models). Chunked fitting, the open data sets, batching, and the experiments were done with Claude. The idea and direction come from the repository owner.

---

### Кратко по-русски

Qwen4-35B-A3B на процессоре вместо родного текстового энкодера Qwen-Image 2.1. Ни одна модель не переобучается. Состояния трёх слоёв Qwen4 переводит маленький линейный переходник со словарной поправкой. Переходник считается одной формулой из «итогов по кускам», поэтому свои промты можно добавить к нашим итогам за секунды, ничего не пересчитывая. В релизе лежат готовый переходник (только открытые данные) и итоги всех открытых кусков. Точность по словам промта на живых чужих промтах 0.71, на трудных контрольных 0.69. Порядка 0.86 уже на глаз не отличить от родного.
