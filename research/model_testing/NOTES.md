# Model Research Notes

Findings from investigating the model repositories before wiring them into the
application. Dates refer to when each fact was verified.

## 2026-12-23/24 — Base model and fine-tune investigation

### The fine-tune: `pokcx/pst-sigil-klein9b`

* **Format: LoRA adapter**, not a full model. Single file
  `pstsigil_klein9b_v1.safetensors`, 165,704,384 bytes (~158 MB), 224 tensors.
* **Base model: `black-forest-labs/FLUX.2-klein-base-9B`** (per the model card
  `base_model:` tag and safetensors metadata `ss_base_model_version:
  flux2_klein_9b`). Note: the *base* (non-distilled) Klein 9B, not the
  instruction-tuned `FLUX.2-klein-9B`.
* **Trained with ai-toolkit 0.14.3** (ostris/ai-toolkit), per the
  `software` metadata field. Rank 32, 2,000 steps, 8 epochs.
* **Trigger word: `pst-sigil`** (model card `instance_prompt`). Prompts must
  start with it to activate the fine-tuned style; the bundled presets include
  it.
* **License: MIT** for the adapter; the base model carries the FLUX.2
  Non-Commercial License and is **gated** (`gated: auto`).
* The adapter repository itself is **ungated** — only the base download needs
  a Hugging Face account that has agreed to the FLUX license.

### Key format: ai-toolkit ≠ diffusers (important)

The adapter's tensor keys use ai-toolkit's naming, e.g.

```
diffusion_model.double_blocks.0.img_attn.qkv.lora_A.weight   (32, 4096)
diffusion_model.double_blocks.0.img_attn.qkv.lora_B.weight   (12288, 32)
diffusion_model.single_blocks.0.linear1.lora_A.weight         ...
```

diffusers' module names are completely different (`transformer_blocks.0.attn.to_q`,
`to_k`, `to_v`, `single_transformer_blocks.N.attn.to_qkv_mlp_proj`, ...).

**Resolution:** diffusers 0.43.0 handles this natively.
`Flux2LoraLoaderMixin.lora_state_dict` (diffusers/loaders/lora_pipeline.py)
detects the `diffusion_model.` prefix and runs
`_convert_non_diffusers_flux2_lora_to_diffusers`
(diffusers/loaders/lora_conversion_utils.py), which fans fused qkv LoRA A/B
tensors out to `to_q/to_k/to_v` and `add_q_proj/add_k_proj/add_v_proj`, maps
`img_attn.proj → attn.to_out.0`, `txt_attn.proj → attn.to_add_out`,
`img_mlp.0/2 → ff.linear_in/linear_out`, `single_blocks.linear1/2 →
single_transformer_blocks.attn.to_qkv_mlp_proj/to_out`.

Verified empirically: converting the real adapter file produces 288 keys, all
prefixed `transformer.`, all containing `lora` — see
`tests/test_lora_compat.py` for the synthetic contract test.

**Consequence for the app:** no custom key remapping code is needed. The
loader simply hands the single-file adapter path to
`pipeline.load_lora_weights()`. This requires the `peft` package (added to
requirements.txt, pinned 0.22.0) because `load_lora_weights` is decorated
with `@require_peft_backend`.

### Base model repository: `black-forest-labs/FLUX.2-klein-base-9B`

* Gated (`gated: auto`, FLUX Non-Commercial License). File downloads return
  **403 GatedRepoError** until the account agrees to the license on
  huggingface.co. Metadata API calls (model_info, tree listing) work without
  agreement — the app can therefore show sizes and file lists before sign-in.
* Diffusers pipeline layout expected (`model_index.json`, `transformer/`,
  `text_encoder/`, `vae/`, `scheduler/`, `tokenizer/`).
* `Flux2KleinPipeline` is the pipeline class (diffusers 0.43.0).

### Reference full repo: `black-forest-labs/FLUX.2-klein-9B` (instruction variant)

Used for format research (the app supports the same diffusers layout):

* `model_index.json` → `_class_name: Flux2KleinPipeline`.
* `transformer/`: 2 shards, ~9.8 GB + ~8.36 GB (bf16, 9B params ≈ 18 GB).
* `text_encoder/`: Qwen 3 8B, 4 shards ~16.3 GB bf16 (confirmed via the
  Comfy-Org mirror `split_files/text_encoders/qwen_3_8b.safetensors`; the raw
  repo is gated).
* `vae/`: 168 MB.
* Redundant single-file `flux-2-klein-9b.safetensors` (18.16 GB) at the repo
  root — excluded from downloads by the root-anchored pattern
  `/flux-2-klein-*.safetensors` in `config/model.json`.
* Total repo ~53 GB; the diffusers subset the app needs is ~34.7 GB.

### Ungated reference: `black-forest-labs/FLUX.2-klein-4B`

* `gated: false`, Apache 2.0. Used for end-to-end machinery testing on
  hardware that cannot (yet) download the gated 9B base.
* transformer 7.75 GB, text_encoder 8.05 GB (2 shards), vae 168 MB.
* Same `Flux2KleinPipeline` class and diffusers layout.

### `Flux2KleinPipeline.__call__` parameters (diffusers 0.43.0)

```
image, prompt, height, width, num_inference_steps, sigmas, guidance_scale,
num_images_per_prompt, generator, latents, prompt_embeds,
negative_prompt_embeds, output_type, return_dict, attention_kwargs,
callback_on_step_end, callback_on_step_end_tensor_inputs, max_sequence_length,
text_encoder_out_layers
```

* **No `negative_prompt` string parameter** → the UI hides the negative
  prompt field unless runtime introspection (`inspect.signature`) says the
  installed pipeline supports it.
* `callback_on_step_end` gives real per-step progress (used by the generation
  engine; no fake progress anywhere).
* `sigmas`/`guidance_scale`: Klein is a distilled/fast model; default
  guidance 1.0, steps 8 are the documented starting points. These are
  provisional until tested against the owner's fine-tune (see
  `research/benchmarks/`).

### No Planescape fine-tune existed before the owner's

Searches for "planescape", "torment", "infinity engine" + flux on the Hugging
Face Hub returned nothing at research time; the owner's `pst-sigil-klein9b`
is the first. Nothing in the app depends on any other repository.

## 2026-12-23 — Hardware / environment verification (this machine)

* NVIDIA RTX 4060 Ti **16 GB** (sm_89, bf16 supported), driver 621.24
  (CUDA 13.5 runtime), 31.8 GB system RAM, Python 3.13.0.
* `torch 2.11.0+cu128` from the CUDA 12.8 wheel index: `cuda.is_available()
  == True`, matmul verified on GPU. The default PyPI Windows torch wheel is
  **CPU-only** — requirements.txt carries the explicit `--extra-index-url`.
* Memory strategy for 16 GB VRAM with the 9B model: `offload`
  (`enable_model_cpu_offload` + VAE tiling). The 9B transformer alone is
  ~18 GB in bf16 and does not fit a 16 GB card together with the text
  encoder; full-gpu placement would need ≥ 24 GB VRAM.
* Disk: E: had 122 GB free at research time; the 9B subset needs ~35 GB.

## End-to-end machinery validation - 2026-12-23 (4B reference)

`research/model_testing/run_e2e.py` completed **PASS** against the ungated
`black-forest-labs/FLUX.2-klein-4B` using the application's real code
paths (inspect → plan → resume-safe download with real byte progress →
marker write → pipeline load with `offload` strategy + bf16 + VAE tiling →
generate → save + metadata):

* 16.0 GB / 18 files downloaded in 22.0 min (~12.4 MB/s).
* Pipeline loaded in ~63 s; components: Qwen2Tokenizer, Qwen3ForCausalLM,
  Flux2Transformer2DModel, AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler.
* 512×512 / 4 steps / seed 1234: 35.3 s on RTX 4060 Ti 16 GB (offload).
* PNG + sidecar metadata verified (lossless save, seed round-trip).
* The image (painted isometric crypt scene) is committed as
  `assets/examples/example_crypt_4b.png`. Full numbers:
  `research/benchmarks/flux2-klein-4b-2026-12-23.md`.

Two bugs were found and fixed by this run: `RepoFolder` entries appearing
in `list_repo_tree` (404 on download) and the ai-toolkit key-format
discovery above.

## Open items / follow-ups

1. **Full 9B verification** (base + owner's LoRA + real generation) requires
   the HF account to agree to the FLUX license at
   https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B — until
   then the gated base cannot be downloaded on any machine/account.
   The 4B end-to-end run (`run_e2e.py`) validates the same code paths
   (download → resume → load → offload → generate → save + metadata).
2. **Quality tuning against the fine-tune**: steps/guidance/resolution and
   prompt phrasing should be re-validated once the 9B stack runs; record
   results in `research/benchmarks/`.
3. If the owner re-trains with a different toolkit (kohya, SimpleTuner,
   diffusers-native), diffusers 0.43 also detects kohya (`.lora_down/.lora_up`)
   and peft (`base_model.model.`) formats; the loader needs no changes for
   those either.

## 2026-12-23/24 — Storage policy (owner decision)

Everything the app saves now defaults to **inside the project folder** and is
gitignored:

* model weights → `models/`
* generated maps → `output/` (was `~/Pictures/InfinityEngineMaps` before)

When the user chooses a different location (wizard "Change...", Settings →
Model storage location, File → Generated maps folder), the choice is written
to **`<repo>/.env`** (gitignored) with keys `IMMG_MODEL_DIR` /
`IMMG_OUTPUT_DIR`. Resolution order: `.env` → app settings → in-repo default
(`app/utils/envfile.py`, `AppSettings.resolved_*`). Settings version 2
migration drops stale v1 path fields so the new policy applies on upgrade.

Note: `peft==0.22.0` was added to requirements.txt during this session —
diffusers' `load_lora_weights` is decorated `@require_peft_backend`, and the
owner's ai-toolkit adapter needs it.

## 2026-12-23/24 — Quantized (GGUF) installation path

Motivation: run the 9B model on GPUs with limited VRAM. The owner supplied a
quantization table (Q2_K … Q8_0 + BF16) with approximate VRAM targets; the
wizard now offers it as a picker with an auto-suggested recommendation
(`app/model/quant.py`, table in `config/model.json` → `gguf.options`).

**Repositories (all ungated, verified via Hub API this session):**

* `unsloth/FLUX.2-klein-base-9B-GGUF` — quantized transformer. Measured
  sizes: Q2_K 3.98 GB … Q8_0 9.98 GB; Q4_K_M = 5,908,912,416 bytes. The repo
  ships only `.gguf` files + gallery images: **no transformer config.json**.
* `unsloth/Qwen3-8B-GGUF` — quantized text encoder (Q4_K_M =
  5,027,784,512 bytes, Apache-2.0). The Flux2KleinPipeline text encoder is a
  Qwen3 8B causal LM (confirmed by component introspection on the 9B/4B
  repos), so this GGUF matches the architecture.
* `unsloth/FLUX.2-klein-base-9B` — **ungated mirror** of the gated BFL base
  (unmodified BF16 diffusers weights per the mirror's NOTICE). Provides the
  VAE (168,120,878 bytes), scheduler, tokenizer and — crucially —
  `transformer/config.json`, which the GGUF loader needs. The FLUX
  Non-Commercial License terms still apply to all of these.

**How diffusers 0.43 loads GGUF (verified in site-packages):**

* `from_pretrained("<bare .gguf file>")` does **not** work: the model class
  first tries to read a config from that path and fails with a JSON decode
  error. There is no `gguf_file=` kwarg on diffusers model classes.
* The supported route is
  `Flux2Transformer2DModel.from_pretrained(config_dir, quantization_config=
  GGUFQuantizationConfig(compute_dtype=…, pre_quantized=True),
  state_dict=load_gguf_checkpoint("<file>.gguf"))`, where `config_dir` holds
  the mirror's `transformer/config.json`. `load_gguf_checkpoint`
  (`diffusers/models/model_loading_utils.py`) parses the file into
  `GGUFParameter` tensors; `GGUFQuantizer` swaps `nn.Linear` modules for
  `GGUFLinear` (dequantizing per forward pass).
* `GGUFLinear` subclasses `nn.Linear`, so peft/LoRA can be applied on top;
  `diffusers/loaders/lora_pipeline.py` references `dequantize_gguf_tensor`
  for exactly this combination.
* The text encoder is loaded with transformers' `gguf_file=` kwarg
  (`AutoModelForCausalLM.from_pretrained(dir, gguf_file="…gguf")`) and kept
  in system RAM so VRAM stays bounded by the quant choice.

**Disk layout** (see `app/model/ggufplan.py`): quantized transformer at the
model folder root, `text_encoder/` GGUF + config, `base/` components
(including `base/transformer/config.json`), LoRA adapter at the root. The BF16
option needs no special machinery — it is the regular LoRA install with the
mirror as base.

**Measured transfer:** 11.3 GB (Q4_K_M path) in 20.2 min ≈ 9.5 MB/s on this
machine; the downloader's resume/skip logic made re-runs instant.

**Loader implementation notes (verified against diffusers 0.43 source):**

* The GGUF repositories ship **FLUX.2 single-file naming**
  (`double_blocks.*`, `img_in`, `time_in`, ...), not diffusers' renamed
  layout. Load through
  `diffusers.loaders.single_file_utils.convert_flux2_transformer_checkpoint_to_diffusers`
  first; `GGUFParameter.__torch_function__` keeps tensors quantized through
  the converter's `torch.chunk`/`swap_scale_shift` operations. After
  conversion the key set matches `Flux2Transformer2DModel` **exactly**
  (233 = 233, zero missing/extra on Q4_K_M).
* `load_state_dict(..., assign=True)` is required: copying into meta
  parameters in place is a silent no-op and leaves the model on meta.
* transformers 5.x dequantizes GGUF text encoders in fp32 and the GGUF file
  stores norm/modulation tensors in fp32; the pipeline derives latents and
  timesteps from `transformer.dtype` (first parameter). The loader therefore
  casts the text encoder and all non-quantized parameters to the compute
  dtype so every tensor matches the dequantized weights.
* `GGUFQuantizationConfig` in diffusers 0.43 does not stringify
  `compute_dtype` in `to_dict()`, which breaks `from_pretrained`'s telemetry
  serialization; the manual quantizer route above avoids that path entirely.

**E2E result (2026-12-24, Q4_K_M on RTX 4060 Ti 16 GB): PASS.**
Pipeline load 131 s; generation 95.8 s wall for 512×512 @ 8 steps (diffusion
loop ~12.5 s; the remainder is CPU-side text encoding, VAE decode and
warm-up). The saved image shows the PST Sigil style with the LoRA applied on
top of the quantized transformer (peft wraps `GGUFLinear` natively), i.e. the
quantization path does not compromise the fine-tune.

**Bootstrap trap (hit for real on 2026-12-24):** Windows PowerShell 5.1
mangles embedded double quotes when passing `-c` arguments to native
commands, so `python -c @"..."@`-style inline snippets with f-string quotes
died with a SyntaxError; combined with `$ErrorActionPreference = "Stop"` in
`scripts/bootstrap.ps1`, the merged stderr then aborted the whole setup
before the app launched. Fixes applied in bootstrap.ps1 section 4: the
runtime probe now uses a single-quoted here-string with quote-free Python
code, and runs with `$ErrorActionPreference` temporarily relaxed so a
failing/informational probe can never abort setup. Rule of thumb: never put
double quotes inside a `-c` payload handed to a native command from PS 5.1.

## 2026-12-24: audit and rebuild

Notes above this line describe the first version. The scripts they mention
(`run_e2e.py`, `run_gguf_e2e.py`) are gone, `tests/test_gpu_end_to_end.py`
does that job now.

* The first version never applied the LoRA on the GGUF path, so its passing
  end-to-end picture was the plain base model. `set_style` now checks for the
  adapter and a GPU test compares pictures with and without it.
* It ran Klein Base with 8 steps and guidance 1, settings for the distilled
  model. That gives mud. Base wants about 20 steps and guidance 4.
* The distilled 9B takes a LoRA trained on Base without trouble: 4 steps,
  about 12 s for 1024 x 768 on an RTX 4060 Ti, against 108 s for Base.
* transformers unpacks a GGUF text encoder to full precision in system memory,
  which failed on a machine with 32 GB. `text_encoder.py` keeps it quantized.
  Loading went from 131 s to 18 s.
* Trigger word: the model card says `pst-sigil`, the 487 captions say
  `pstsigil`. Pictures with either are nearly the same.
* Layout pictures work as a reference image if the prompt has a color legend.
* Training Klein Base Q4_K_M with rank 32 at 1024 pixels: 12.4 s per step and
  10.4 GB at most. Speed and loss match an ai-toolkit run on the same card.
