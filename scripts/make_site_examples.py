"""Makes the example maps for the website (assets/examples/site/).

Uses the app's own pipeline code, the same path the Create tab takes:
Klein 9B Base with the Sigil style, 24 steps, guidance 4. Fixed seeds, so
re-running reproduces the same pictures.

Run from the project root:

    .venv\\Scripts\\python.exe scripts\\make_site_examples.py

Nothing here is user-facing; it exists so the Pages site can show real
output instead of placeholders.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.generation.engine import GenerationEngine          # noqa: E402
from app.generation.prompts import compose                  # noqa: E402
from app.generation.settings import GenerationSettings      # noqa: E402
from app.layout.plan import Layout, TEMPLATES                # noqa: E402
from app.model import library, loader                        # noqa: E402
from app.model.config import load_model_config               # noqa: E402

OUT = ROOT / "assets" / "examples" / "site"
PRESETS = json.loads((ROOT / "assets" / "presets"
                      / "environment_presets.json").read_text(encoding="utf-8"))

# (file stem, preset id, layout template or None, light, palette, seed)
EXAMPLES = (
    ("hive_square", "hive_square", None, "Night",
     "Rust and brown (Torment)", 1001),
    ("docks", "docks", None, "Overcast", "Rust and brown (Torment)", 1002),
    ("crypt", "crypt", None, "Eerie glow", "Cold greys", 1003),
    ("temple_hall", "temple", None, "Daylight", "Warm stone", 1004),
    ("forest_road", "road", None, "Late afternoon", "Earthy greens", 1005),
    ("layout_square", "hive_square", "Open square", "Late afternoon",
     "Rust and brown (Torment)", 1006),
)


def words(section: str, name: str) -> str:
    return next(p["words"] for p in PRESETS[section] if p["name"] == name)


def preset(pid: str) -> dict:
    return next(p for p in PRESETS["presets"] if p["id"] == pid)


def main() -> int:
    import torch

    OUT.mkdir(parents=True, exist_ok=True)
    config = load_model_config()
    vram = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    lib = library.scan([ROOT / "models"], config)
    model = next(m for m in lib.models
                 if m.variant == "base" and m.quant == "Q4_K_M")
    style = next(s for s in lib.styles
                 if s.path.name == config.adapter_file)
    print(f"model: {model.path.name}  style: {style.path.name}  "
          f"vram: {vram:.0f} GB", flush=True)

    pipe, keep = loader.load_pipeline(model, lib, distilled=False,
                                      vram_gb=vram,
                                      report=lambda s: print(s, flush=True))
    engine = GenerationEngine(pipe, model, distilled=False, keep_on_gpu=keep,
                              style=style, strength=1.0)

    for stem, pid, template, light, palette, seed in EXAMPLES:
        item = preset(pid)
        settings = GenerationSettings(
            prompt=compose(item["prompt"], config.trigger_word,
                           words("light", light), words("palette", palette)),
            description=item["prompt"], light=light, palette=palette,
            negative_prompt="people, text", width=1024, height=1024,
            seed=seed, steps=24, guidance_scale=4.0, num_images=1)
        layout = None
        note = ""
        if template:
            plan = next(t for t in TEMPLATES if t.name == template)
            layout = Layout(1024, 1024)
            layout.apply_template(plan)
            sketch = layout.to_image()
            sketch.save(OUT / f"{stem}_sketch.png")
            note = layout.note()
            layout = sketch
        print(f"{stem}: generating ...", flush=True)
        started = time.time()
        results = engine.generate(settings, layout=layout, layout_note=note)
        made = results[0]
        image = made.image.convert("RGB")
        image.save(OUT / f"{stem}.jpg", quality=88, optimize=True)
        sidecar = dict(made.metadata)
        sidecar["example"] = {"stem": stem, "preset": pid, "template": template,
                              "light": light, "palette": palette}
        (OUT / f"{stem}.json").write_text(
            json.dumps(sidecar, indent=2), encoding="utf-8")
        print(f"{stem}: done in {time.time() - started:.0f}s "
              f"(seed {made.seed_used})", flush=True)

    print("all examples written to", OUT, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())