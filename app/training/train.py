"""Trains a style (LoRA) on the packed Klein 9B Base model.

Runs as its own process: ``python -m app.training.train job.json``. That way
all graphics memory is free again when it ends, and a crash can't take the app
down. It prints one JSON object per line for the app to read.

The base model stays packed and frozen. Only the small style layers on top of
it learn, which is what makes this fit on a 12 or 16 GB card.
"""
from __future__ import annotations

import gc
import json
import logging
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from ..utils.errors import UserFacingError, describe_error

RANK = 32
LEARNING_RATE = 1e-4
WARMUP = 50
CAPTION_DROPOUT = 0.05
PREVIEW_STEPS = 20
PREVIEW_SIZE = (768, 576)
# The same layers the Sigil style was trained on.
TARGETS = (r".*(attn\.(to_q|to_k|to_v|to_out\.0|add_[qkv]_proj|to_add_out"
           r"|to_qkv_mlp_proj)|single_transformer_blocks\.\d+\.attn\.to_out"
           r"|ff(_context)?\.linear_(in|out))")


@dataclass
class TrainJob:
    name: str
    trigger: str
    dataset: str
    output: str             # the .safetensors to write
    model: str              # packed Klein 9B Base
    text_encoder: str
    components: str
    work: str               # test pictures and the stop file go here
    steps: int = 1500
    save_every: int = 250
    preview_every: int = 250
    test_prompt: str = ""
    resume: bool = False
    seed: int = 42

    @property
    def stop_file(self) -> Path:
        return Path(self.work) / "stop"

    def save(self) -> Path:
        Path(self.work).mkdir(parents=True, exist_ok=True)
        path = Path(self.work) / "job.json"
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return path


def tell(**event) -> None:
    print(json.dumps(event), flush=True)


def steps_done(output: Path) -> int:
    """How far an earlier run got, from the note next to the style."""
    try:
        return int(json.loads(output.with_suffix(".json").read_text("utf-8"))
                   .get("steps", 0)) if output.is_file() else 0
    except (OSError, ValueError):
        return 0


class Trainer:
    def __init__(self, job: TrainJob):
        import torch

        from ..model.loader import compute_dtype

        self.job = job
        self.output = Path(job.output)
        self.dtype = compute_dtype()
        self.torch = torch
        self.pipe = None

    def stopping(self) -> bool:
        return self.job.stop_file.exists()

    def free(self) -> None:
        gc.collect()
        self.torch.cuda.empty_cache()

    # -- preparation -------------------------------------------------------
    def read_captions(self, captions: list[str]) -> dict:
        from diffusers import Flux2KleinPipeline
        from transformers import AutoTokenizer

        from ..model.text_encoder import load_text_encoder

        tell(stage="Loading the text encoder")
        encoder = load_text_encoder(Path(self.job.text_encoder),
                                    self.dtype).to("cuda")
        pipe = Flux2KleinPipeline(
            scheduler=None, vae=None, transformer=None, text_encoder=encoder,
            tokenizer=AutoTokenizer.from_pretrained(
                str(Path(self.job.components) / "tokenizer"),
                local_files_only=True))
        texts = {}
        with self.torch.no_grad():
            for i, caption in enumerate(captions):
                tell(stage="Reading captions", done=i, total=len(captions))
                texts[caption] = pipe.encode_prompt(
                    caption, device="cuda")[0].cpu()
        del pipe, encoder
        self.free()
        return texts

    def read_pictures(self, paths: list[Path]) -> list:
        import numpy as np
        from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline
        from PIL import Image

        vae = AutoencoderKLFlux2.from_pretrained(
            str(Path(self.job.components) / "vae"), torch_dtype=self.dtype,
            local_files_only=True).to("cuda")
        pipe = Flux2KleinPipeline(scheduler=None, vae=vae, transformer=None,
                                  text_encoder=None, tokenizer=None)
        latents = []
        with self.torch.no_grad():
            for i, path in enumerate(paths):
                if self.stopping():
                    break
                tell(stage="Reading pictures", done=i, total=len(paths))
                with Image.open(path) as im:
                    im = im.convert("RGB")
                    im = im.crop((0, 0, im.width // 32 * 32,
                                  im.height // 32 * 32))
                    pixels = self.torch.from_numpy(np.array(im))
                pixels = pixels.permute(2, 0, 1)[None].to("cuda", self.dtype)
                latents.append(pipe._encode_vae_image(
                    pixels / 127.5 - 1, None).cpu())
        self.vae = vae.to("cpu")
        self.free()
        return latents

    def load_model(self):
        from peft import LoraConfig
        from peft.utils import set_peft_model_state_dict
        from safetensors.torch import load_file

        from ..model.loader import load_transformer

        tell(stage="Loading the Base model")
        model = load_transformer(Path(self.job.model),
                                 Path(self.job.components), self.dtype)
        model.requires_grad_(False)
        model.to("cuda")
        model.add_adapter(LoraConfig(r=RANK, lora_alpha=RANK,
                                     init_lora_weights="gaussian",
                                     target_modules=TARGETS))
        if self.job.resume and self.output.is_file():
            saved = {k.removeprefix("transformer."): v
                     for k, v in load_file(str(self.output)).items()}
            result = set_peft_model_state_dict(model, saved)
            if result and result.unexpected_keys:
                raise UserFacingError(
                    "Can't continue from that style",
                    f"{self.output.name} was not made by this app.",
                    "Start over with a new style name.")
        self.params = [p for p in model.parameters() if p.requires_grad]
        for p in self.params:
            p.data = p.data.float()
        model.enable_gradient_checkpointing()
        self.model = model

    # -- training ----------------------------------------------------------
    def loss(self, latents, text):
        torch = self.torch
        from diffusers import Flux2KleinPipeline as P

        latents = latents.to("cuda", torch.float32)
        noise = torch.randn_like(latents)
        # Mostly mid noise levels, leaning to the noisy side where the
        # composition and colours are decided.
        sigma = torch.sigmoid(torch.randn(1, device="cuda") + 0.5)
        noisy = (1 - sigma) * latents + sigma * noise
        text = text.to("cuda", self.dtype)
        guess = self.model(
            hidden_states=P._pack_latents(noisy).to(self.dtype),
            timestep=sigma.to(self.dtype), guidance=None,
            encoder_hidden_states=text,
            txt_ids=P._prepare_text_ids(text).to("cuda"),
            img_ids=P._prepare_latent_ids(noisy).to("cuda"),
            return_dict=False)[0]
        return torch.nn.functional.mse_loss(
            guess.float(), P._pack_latents(noise - latents))

    def save(self, step: int) -> None:
        from diffusers import Flux2KleinPipeline
        from peft.utils import get_peft_model_state_dict

        layers = {k: v.to(self.dtype).cpu()
                  for k, v in get_peft_model_state_dict(self.model).items()}
        self.output.parent.mkdir(parents=True, exist_ok=True)
        # Written next to the old file first, so a crash can't ruin it.
        fresh = self.output.stem + ".saving.safetensors"
        Flux2KleinPipeline.save_lora_weights(
            str(self.output.parent), transformer_lora_layers=layers,
            weight_name=fresh)
        (self.output.parent / fresh).replace(self.output)
        self.output.with_suffix(".json").write_text(json.dumps({
            "name": self.job.name, "trigger_word": self.job.trigger,
            "steps": step, "dataset": self.job.dataset}, indent=2),
            encoding="utf-8")
        tell(saved=str(self.output), step=step)

    def preview(self, step: int, text, empty) -> None:
        from diffusers import (FlowMatchEulerDiscreteScheduler,
                               Flux2KleinPipeline)

        torch = self.torch
        tell(stage="Painting a test picture", step=step)
        self.model.eval()
        self.vae.to("cuda")
        # The pipeline goes by the first parameter's number type, and the
        # style layers learn in fp32. Lend it rounded copies.
        exact = [p.data for p in self.params]
        for p in self.params:
            p.data = p.data.to(self.dtype)
        pipe = Flux2KleinPipeline(
            scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(
                str(Path(self.job.components) / "scheduler"),
                local_files_only=True),
            vae=self.vae, text_encoder=None, tokenizer=None,
            transformer=self.model)
        pipe.set_progress_bar_config(disable=True)
        path = Path(self.job.work) / f"test_{step:05d}.png"
        try:
            pipe(prompt_embeds=text.to("cuda"),
                 negative_prompt_embeds=empty.to("cuda"),
                 width=PREVIEW_SIZE[0], height=PREVIEW_SIZE[1],
                 num_inference_steps=PREVIEW_STEPS, guidance_scale=4.0,
                 generator=torch.Generator("cuda").manual_seed(self.job.seed)
                 ).images[0].save(path)
            tell(preview=str(path), step=step)
        except Exception as exc:
            # Hours of training shouldn't end over a test picture.
            logging.exception("Test picture failed")
            self.job.preview_every = 0
            tell(warning=f"The test picture failed, so there won't be any "
                         f"more of them. Training goes on. ({exc})")
        finally:
            for p, data in zip(self.params, exact):
                p.data = data
            self.vae.to("cpu")
            self.model.train()
            self.free()
            tell(stage="Training", step=step, total=self.job.steps)

    def run(self) -> None:
        torch = self.torch
        from .dataset import read_tiles

        job = self.job
        tiles = read_tiles(Path(job.dataset))
        if not tiles:
            raise UserFacingError("The training set is empty",
                                  f"No pictures with captions in {job.dataset}.",
                                  "Make the training set again.")
        random.seed(job.seed)
        torch.manual_seed(job.seed)
        test = job.test_prompt or tiles[0][1]
        texts = self.read_captions(
            list(dict.fromkeys([*(c for _p, c in tiles), test, ""])))
        latents = self.read_pictures([p for p, _c in tiles])
        if self.stopping():
            tell(done=True, step=0, stopped=True)
            return
        self.load_model()
        first = steps_done(self.output) if job.resume else 0
        optimizer = torch.optim.AdamW(self.params, lr=LEARNING_RATE,
                                      weight_decay=1e-4)
        self.model.train()
        order: list[int] = []
        smooth, saved_at, step, started = None, first, first, time.monotonic()
        tell(stage="Training", step=first, total=job.steps)
        while step < job.steps and not self.stopping():
            if not order:
                order = random.sample(range(len(tiles)), len(tiles))
            pick = order.pop()
            caption = "" if random.random() < CAPTION_DROPOUT \
                else tiles[pick][1]
            for group in optimizer.param_groups:
                group["lr"] = LEARNING_RATE * min(1, (step - first + 1) / WARMUP)
            loss = self.loss(latents[pick], texts[caption])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            value = loss.item()
            smooth = value if smooth is None else .97 * smooth + .03 * value
            pace = (time.monotonic() - started) / (step - first)
            tell(step=step, total=job.steps, loss=round(smooth, 4),
                 seconds_left=round(pace * (job.steps - step)),
                 memory_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))
            if step % job.save_every == 0:
                self.save(step)
                saved_at = step
            if job.preview_every and step % job.preview_every == 0 \
                    and not self.stopping():
                paused = time.monotonic()
                self.preview(step, texts[test], texts[""])
                started += time.monotonic() - paused
        if step > saved_at:
            self.save(step)
        tell(done=True, step=step, stopped=step < job.steps)


def main() -> int:
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    try:
        job = TrainJob(**json.loads(Path(sys.argv[1]).read_text("utf-8")))
        job.stop_file.unlink(missing_ok=True)
        Trainer(job).run()
        return 0
    except Exception as exc:
        logging.exception("Training failed")
        if isinstance(exc, UserFacingError):
            title, message, hint = exc.title, exc.message, exc.hint
        elif "out of memory" in str(exc).lower():
            title = "Not enough graphics memory for training"
            message = "Your graphics card ran out of memory."
            hint = ("Close games and other programs that use the card. If it "
                    "still doesn't fit, make the training set again with "
                    "smaller tiles, or use a smaller Base model.")
        else:
            title, message, hint = describe_error(exc)
        tell(error=[title, message, hint])
        return 1


if __name__ == "__main__":
    sys.exit(main())
