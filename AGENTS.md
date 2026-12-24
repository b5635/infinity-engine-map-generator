# AGENTS.md - Guide for AI-assisted development

This document explains how this codebase is organized and the rules it
follows, so AI coding agents (and humans) can extend it safely.

## What this project is

A Windows desktop app that makes Infinity Engine style area backgrounds with
FLUX.2 Klein 9B and LoRA styles. It also paints layouts, edits walk maps,
reads areas out of installed games, exports area files and trains styles. The
[README](README.md) is for users, [docs/](docs/) has the details, and
[docs/GUIDE.md](docs/GUIDE.md) is also the in-app help.

## Non-negotiable rules (from the project spec)

These rules exist because the user experience depends on them. **Do not
violate them when changing code:**

1. **No fake progress.** Every progress indicator must reflect real work:
   real bytes downloaded, real diffusion steps completed. If a stage cannot
   be measured, show an indeterminate indicator labeled as such - never a
   fabricated percentage.
2. **Never block the GUI thread.** Downloads, model inspection, model loading
   and generation all run in `QThread` workers (`app/workers/`) that report
   through signals. UI code must never call blocking I/O or inference.
3. **Never silently download duplicate weights.** `plan_model` only lists what
   no model folder has yet, and the Models tab shows the sizes and asks before
   anything starts. Each file is checked against its SHA-256.
4. **Look at files before trusting them.** `app/model/library.py` reads
   headers to tell whether a style fits Klein 9B. Files that don't fit are
   listed greyed out, never loaded.
5. **Never expose settings the model doesn't support.** The negative prompt
   only shows for Base (`Variant.distilled` is false). The fast model ignores
   guidance.
6. **Handle VRAM shortages with clear errors, not crashes.**
   `loader.check_can_run` refuses early. Running out later becomes a
   `UserFacingError`.
7. **Pin tested dependency versions.** `requirements.txt` carries exact pins
   validated on the reference machine. Adding/upgrading a dependency means
   re-validating and updating the pins + the "Tested configuration" comment.
8. **Separate GPU from CPU tests.** GPU-dependent tests are marked `@pytest.mark.gpu`
   and skipped unless explicitly selected (`pytest -m gpu`). They must never
   download anything.
9. **Validation without the full model.** `scripts/validate_app.py` checks
   the app end-to-end without model weights; keep it working when you touch
   anything user-facing.
10. **The owner supplies the model list.** `config/model.json` is the single
    swap point. Never hardcode repository IDs in application code.
11. **Never write into a game folder.** Games are only read, and `export_area`
    refuses a target that is part of one.
12. **No setup wizard.** The app opens normally whatever is missing. Each tab
    says in place what it needs and where to get it.

## Architecture

```
Start.bat > scripts/bootstrap.ps1 > .venv > pythonw -m app.main

app/main.py      opens the window, then starts the hardware check and scan
app/window.py    MainWindow: tabs, menus, status bar, closing
app/session.py   Session: what the tabs share (settings, library, engine, the
                 open map) and run_engine(), the only way to use the model

app/pages/       one file per tab: create, layout, walk, games, train, models
app/widgets/     canvas (zoom, paint, overlay), brushes, history strip, theme,
                 common (cards, buttons, progress row, show_error, ask)
app/workers/     task.py   run_task(): any function in a QThread
                 training.py  starts the training process, reads its events

Without Qt:
app/model/       config, library (scan + download plans), downloader, quant
                 (size advice), loader, text_encoder (GGUF to transformers)
app/generation/  engine (generate, repaint, extend), prompts, settings,
                 presets, metadata
app/layout/      plan.py: brushes, templates, layout to picture and walk map
app/walkmap/     grid.py: editing, undo, checks. guess.py: small network
app/infinity/    reads KEY/BIF/WED/TIS/PVRZ, finds games, writes areas
app/training/    dataset.py: tiles and captions. train.py: LoRA training
app/history/ app/settings/ app/utils/
```

### Things worth knowing

* **Background work goes through `run_task`.** Callbacks run on the GUI
  thread, `on_finished` always comes last. Never connect a worker signal
  straight to a lambda, it would run on the worker thread.
* **Errors:** raise `UserFacingError(title, message, hint)` where the reason
  is known. `describe_error` covers the rest. Pages call `show_error`.
* **GGUF loading** (`loader.load_transformer`): the files use the original
  FLUX.2 names and go through the diffusers converter. LoRAs must be added
  with `load_lora_weights` after the weights are in place, and `set_style`
  checks that an adapter is really there. The first version skipped this and
  made maps without the style.
* **Memory:** with enough VRAM the transformer stays on the card. Otherwise
  it swaps with the text encoder (`keep_on_gpu` in the engine). Encoded
  prompts are cached, so a new seed doesn't load the encoder again.
* **Layouts** reach the model as a reference image plus a color legend in the
  prompt (`Layout.note`). Without the legend it follows them badly.
* **Big pictures:** repaint and extend work in overlapping windows of at most
  1024 pixels and blend them. When extending, the model only sees
  what is close to the new part (`_look_nearby`), or it paints copies. Pixels outside the mask are copied back exactly.
* **Walk map cells** are 16 x 12 pixels, values are the search map's own
  terrain numbers. The file next to a picture is `<name>_SR.BMP`.
* **Training is its own process** (`python -m app.training.train job.json`),
  so all graphics memory is free again when it ends. It prints one JSON event
  per line. Creating the stop file ends it after the current step.
* **Prompts** follow the training captions: trigger word, view, description,
  light, colors (`prompts.compose`). Change it only together with
  `training/dataset.py`.
* **Storage:** `.env` beats settings beats the default inside the project.
  `models/`, `output/`, `training/` and `logs/` are gitignored.

## Testing

```powershell
.venv\Scripts\python.exe -m pytest          # core + offscreen GUI (fast)
.venv\Scripts\python.exe -m pytest -m gpu   # + GPU integration (needs model)
.venv\Scripts\python.exe scripts\validate_app.py
```

* GUI tests run with `QT_QPA_PLATFORM=offscreen` (set in `tests/conftest.py`).
* Tests that touch `%APPDATA%` must redirect it (see
  `tests/test_presets_settings.py` for the monkeypatch pattern) - never write
  to the real user profile from tests.
* Network is mocked in repo/downloader tests (`unittest.mock` on `HfApi` /
  `hf_hub_download`). No test may hit the network.
* `pytest -m gpu` uses the models you have and skips when there are none. Set
  `IMMG_TEST_MODELS` to look in more folders.
* In GUI tests wait with a `QEventLoop`. `QTest.qWait` holds the GIL and
  starves worker threads.

## Changing the model

1. Edit `config/model.json`: `MODEL_REPO_ID`, `adapter_file` and
   `trigger_word` for another style, `variants` for other base files.
2. Check the ideas in `assets/presets/` still fit the style.
3. Run `pytest`, `pytest -m gpu` and `validate_app.py`.

## File-keeping conventions

* Model weights, venv, runtime downloads and logs are gitignored - they are
  machine state, never repository content.
* `research/` holds notes and benchmarks (documentation of *why* things are
  the way they are); it is committed but weight-sized artifacts are not.
* Batch files must work without PowerShell profile tricks; the hidden-relaunch
  pattern in `Start.bat` uses an argument marker (`--hidden-run`) because
  environment variables do not survive `Start-Process`.

## Reference material

* The owner's model card: https://huggingface.co/pokcx/pst-sigil-klein9b
* Verified research findings: `research/model_testing/NOTES.md`
* The reference repository `D:\pst-encounters` informed organizational
  choices only; this project must not import from or modify it.