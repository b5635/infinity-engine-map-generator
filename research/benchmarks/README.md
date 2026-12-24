# Benchmarks

Quality and performance notes for the generation stack. One file per model
configuration; record real numbers only - never estimate in this folder.

## Template

```markdown
# <model repo>@<revision> - <date>

## Environment
- GPU / VRAM / driver
- System RAM
- torch / diffusers / transformers versions (from requirements.txt)
- Memory strategy used (full-gpu | offload)

## Settings tested
- resolution, steps, guidance, seed(s), prompt(s)

## Results
| run | seed | steps | time (s) | peak VRAM (GB) | peak RAM (GB) | notes |
|-----|------|-------|----------|----------------|---------------|-------|

## Quality observations
- trigger word effect (with/without `pst-sigil`)
- style fidelity vs Planescape: Torment references
- artifacts / failures observed

## Recommended defaults for this configuration
- steps: ...
- guidance: ...
- resolution: ...
```

## Status

* **FLUX.2-klein-4B (machinery validation)** - DONE:
  [flux2-klein-4b-2026-12-23.md](flux2-klein-4b-2026-12-23.md); example
  image in `assets/examples/example_crypt_4b.png`.
* **FLUX.2-klein-9B and base-9B with the Sigil style**: numbers are in
  [NOTES.md](../model_testing/NOTES.md), under 2026-12-24.
