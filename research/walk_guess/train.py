"""Trains the network behind "Guess from the picture" on the Walk map tab.

    python research/walk_guess/train.py prepare <cache folder>
    python research/walk_guess/train.py train <cache folder>

``prepare`` reads areas and their search maps out of the installed games (only
reads, never writes there). ``train`` writes assets/walk_guess.safetensors.
Whole areas are held out for the score, so it never grades maps it has seen.
"""
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

GAME = None


def _open(path):
    global GAME
    from app.infinity.game import Game
    GAME = Game(path)


def _one(job):
    game_id, name, cache = job
    from app.infinity.area import load_search_map, render_area
    from app.walkmap.grid import WALKABLE, fit_grid
    from app.walkmap.guess import to_input
    try:
        image = to_input(render_area(GAME, name))
        shape = image.shape[0] // 4, image.shape[1] // 4
        walk = WALKABLE[np.minimum(fit_grid(load_search_map(GAME, name), shape), 15)]
        if min(shape) < 40 or not 0.03 < walk.mean() < 0.97:
            return None
        np.savez_compressed(Path(cache) / f"{game_id}_{name}.npz", image=image,
                            walk=walk)
        return name
    except Exception as exc:
        return f"{name}: {exc!r}"


def prepare(cache: Path) -> None:
    from app.infinity.detect import find_games
    from app.infinity.game import Game
    cache.mkdir(parents=True, exist_ok=True)
    seen = set()
    for install in find_games():
        kind = (install.game_id, "Enhanced" in install.name)
        if kind in seen or (install.game_id, True) in seen:
            continue
        seen.add(kind)
        areas = [a for a in Game(install.path).areas()]
        with ProcessPoolExecutor(6, initializer=_open,
                                 initargs=(install.path,)) as pool:
            got = [r for r in pool.map(
                _one, [(install.game_id, a, str(cache)) for a in areas]) if r]
        print(install.name, len(areas), "areas,", sum(":" not in g for g in got),
              "used", [g for g in got if ":" in g][:3], flush=True)


def train(cache: Path, steps: int = 6000, size: int = 256) -> None:
    import torch
    from safetensors.torch import save_file
    from torch import nn

    from app.walkmap.guess import STRIDE, WEIGHTS, WalkNet
    data = [(p.stem, *(np.load(p)[k] for k in ("image", "walk")))
            for p in sorted(cache.glob("*.npz"))]
    held = [d for d in data if zlib.crc32(d[0].encode()) % 8 == 0]
    used = [d for d in data if zlib.crc32(d[0].encode()) % 8]
    print(len(used), "to learn from,", len(held), "held out")
    # Torment looks different from the rest and is what this app is mostly for.
    weights = np.array([3.0 if n.startswith("pst") else 1.0 for n, *_ in used])
    rng = np.random.default_rng(0)
    net = WalkNet().cuda()
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.02)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)

    def batch(n=16):
        xs, ys = [], []
        for i in rng.choice(len(used), n, p=weights / weights.sum()):
            _n, image, walk = used[i]
            c = size // 4
            r0 = rng.integers(0, max(1, walk.shape[0] - c + 1))
            c0 = rng.integers(0, max(1, walk.shape[1] - c + 1))
            x = image[r0 * 4:(r0 + c) * 4, c0 * 4:(c0 + c) * 4]
            y = walk[r0:r0 + c, c0:c0 + c]
            x = np.pad(x, ((0, size - x.shape[0]), (0, size - x.shape[1]), (0, 0)))
            y = np.pad(y, ((0, c - y.shape[0]), (0, c - y.shape[1])))
            if rng.random() < .5:
                x, y = x[:, ::-1], y[:, ::-1]
            # brightness, contrast and tint, so other styles work too
            x = ((x / 255.0) ** rng.uniform(.6, 1.5)) * rng.uniform(.7, 1.4) \
                * rng.uniform(.85, 1.15, 3)
            xs.append(np.clip(x, 0, 1).astype(np.float32))
            ys.append(y.astype(np.float32))
        return (torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).cuda(),
                torch.from_numpy(np.stack(ys)).cuda())

    def score():
        net.eval()
        by_game = {}
        with torch.inference_mode():
            for name, image, walk in held:
                x = torch.from_numpy(image.copy()).permute(2, 0, 1)[None].cuda() / 255
                pad = ((-x.shape[3]) % STRIDE, (-x.shape[2]) % STRIDE)
                x = nn.functional.pad(x, (0, pad[0], 0, pad[1]), mode="replicate")
                guess = (net(x)[0, :walk.shape[0], :walk.shape[1]] > 0).cpu().numpy()
                both = (guess & walk).sum() / max(1, (guess | walk).sum())
                by_game.setdefault(name.split("_")[0], []).append(
                    ((guess == walk).mean(), both, max(walk.mean(), 1 - walk.mean())))
        net.train()
        return {g: [round(float(v), 3) for v in np.mean(s, 0)] + [len(s)]
                for g, s in by_game.items()}

    start = time.time()
    for step in range(1, steps + 1):
        x, y = batch()
        with torch.autocast("cuda", torch.bfloat16):
            loss = nn.functional.binary_cross_entropy_with_logits(net(x).float(), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()
        if step % (steps // 4) == 0:
            print(step, round(loss.item(), 3), round(time.time() - start), "s",
                  "accuracy, overlap, always-same-answer accuracy, maps:", score(),
                  flush=True)
    save_file({k: (v.half() if v.is_floating_point() else v).cpu().contiguous()
               for k, v in net.state_dict().items()}, str(WEIGHTS))
    print("saved", WEIGHTS, WEIGHTS.stat().st_size)


if __name__ == "__main__":
    {"prepare": prepare, "train": train}[sys.argv[1]](Path(sys.argv[2]))
