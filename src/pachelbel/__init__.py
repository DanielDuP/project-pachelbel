"""Project Pachelbel: a simulated 64-string soundboard tuned to D major."""

import argparse
import json
from pathlib import Path
import time

import jax

jax.config.update("jax_enable_x64", True)


def main() -> None:
    parser = argparse.ArgumentParser(prog="pachelbel", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    ev = sub.add_parser("eval", help="evaluate a saved 219-parameter checkpoint via closed-loop settling")
    ev.add_argument("checkpoint", nargs="?", type=Path, default=Path("checkpoints/ep50.npz"))
    ev.add_argument("--seed", type=int, default=1)
    ev.add_argument("--settle-workers", type=int, default=6)
    ev.add_argument("--out", type=Path, default=None)

    tr = sub.add_parser("train", help="train the 219-parameter board from scratch and evaluate on test digits")
    tr.add_argument("--epochs", type=int, default=50)
    tr.add_argument("--lr", type=float, default=0.03)
    tr.add_argument("--seed", type=int, default=1)
    tr.add_argument("--workers", type=int, default=8)
    tr.add_argument("--settle-workers", type=int, default=6)
    tr.add_argument("--out", type=Path, default=Path("runs/train"))

    bl = sub.add_parser("baselines", help="run scikit-learn digital baselines on the identical 7-digit split")
    bl.add_argument("--seed", type=int, default=1)

    cn = sub.add_parser("canon", help="render four-voice Pachelbel's Canon WAV tracks from held-out test digits")
    cn.add_argument("--checkpoint", type=Path, default=Path("checkpoints/ep50.npz"))
    cn.add_argument("--all-checkpoints", action="store_true", help="also render ep0, ep5, and ep15 progression tracks")
    cn.add_argument("--settle-workers", type=int, default=6)
    cn.add_argument("--out", type=Path, default=Path("runs/canon"))

    args = parser.parse_args()

    if args.command == "eval":
        from . import board as bd
        from .data import load_digit_split

        p = bd.load(args.checkpoint)
        data = load_digit_split(seed=args.seed)
        res = bd.evaluate(bd.board(), p, data.x_test, data.y_test, settle_workers=args.settle_workers)
        acc = 100.0 * res["correct"] / res["images"]
        print(
            f"{args.checkpoint}: {res['parameters']} params, {res['resonators']} resonators | "
            f"test={res['correct']}/{res['images']} ({acc:.1f}%) | "
            f"settled={res['settled']}/{res['images']} | "
            f"purity={100.0 * res['mean_purity']:.2f}% | "
            f"median_settle={res['median_seconds_to_settle']:.1f}s"
        )
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(res, indent=1) + "\n")
    elif args.command == "train":
        from . import board as bd
        from .data import load_digit_split

        args.out.mkdir(parents=True, exist_ok=True)
        data = load_digit_split(seed=args.seed)
        t0 = time.time()
        p = bd.train(bd.init_params(seed=args.seed), data, epochs=args.epochs, lr=args.lr, seed=args.seed, workers=args.workers)
        train_s = round(time.time() - t0, 1)
        ckpt_path = args.out / f"ep{args.epochs}.npz"
        bd.save(ckpt_path, p)
        res = bd.evaluate(bd.board(), p, data.x_test, data.y_test, settle_workers=args.settle_workers)
        res["train_seconds"] = train_s
        (args.out / "test_results.json").write_text(json.dumps(res, indent=1) + "\n")
        acc = 100.0 * res["correct"] / res["images"]
        print(
            f"Saved {ckpt_path} ({train_s}s) | test={res['correct']}/{res['images']} ({acc:.1f}%) | "
            f"settled={res['settled']}/{res['images']} | purity={100.0 * res['mean_purity']:.2f}%"
        )
    elif args.command == "baselines":
        from .data import run_baselines

        run_baselines(seed=args.seed)
    elif args.command == "canon":
        from . import canon

        canon.render_canon(
            checkpoint=args.checkpoint,
            out_dir=args.out,
            all_checkpoints=args.all_checkpoints,
            settle_workers=args.settle_workers,
        )
