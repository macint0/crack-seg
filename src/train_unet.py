"""Train / validate / predict U-Net variants on Crack500. Built to run on Colab.

Experiment ladder (each row adds one change; same schedule, crop, seed for all):
    baseline   --arch unet      --loss bce
    (a)        --arch resnet34  --loss bce                     pretrained ImageNet encoder
    (b)        --arch resnet34  --loss dice_bce                imbalance-aware loss
    (c)        --arch resnet34  --loss dice_bce --synth-p 0.5  + synthetic crack augmentation

    python -m src.train_unet --name baseline --arch unet --loss bce --out /content/drive/MyDrive/crack-seg/runs
    python -m src.train_unet --name smoke --limit 16 --epochs 1 --workers 0      # quick local check

Robustness: a `last.pt` checkpoint (model + optimiser + scheduler + scaler + history) is written to
<out>/<name>/ every epoch; rerunning the same command resumes from it. `best.pt` tracks best val ODS.
After training, score maps for Crack500-test, DeepCrack and CFD are written to <out>/<name>/preds/
as 8-bit PNGs, so evaluation (src/evaluate.py) can run locally for every method the same way.
"""
from __future__ import annotations

import argparse
import json
import os
import math
import random
import tarfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .augment import parse_aug
from .datasets import CrackDataset, list_pairs
from .losses import get_loss
from .metrics import aggregate, image_counts
from .models import build_model, n_params
from .paths import CHECKPOINTS
from .preprocess import parse_config


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="run name (folder under --out)")
    ap.add_argument("--out", default=str(CHECKPOINTS), help="run root; point at Google Drive on Colab")
    ap.add_argument("--arch", default="unet", choices=["unet", "resnet34", "resnet34_rand", "mixercseg"])
    ap.add_argument("--loss", default="bce", choices=["bce", "dice_bce", "focal_dice", "mixer_bce_dice"])
    ap.add_argument("--pre", default="none", help="preprocessing spec, see preprocess.parse_config")
    ap.add_argument("--aug", default="default", help="standard augmentation spec, see augment.parse_aug")
    ap.add_argument("--synth-p", type=float, default=0.0, help="prob. of pasting synthetic cracks on a sample")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--crop", type=int, default=320, help="train crop; <= 0 = full image (needs --bs 1 if sizes differ)")
    ap.add_argument("--pad", type=int, default=32, help="eval padding multiple; 1 = none (models that resize internally)")
    ap.add_argument("--sched", default="cosine", choices=["cosine", "poly"],
                    help="cosine: warmup + cosine (ours); poly: linear decay to 1e-6, no warmup (MixerCSeg's PolyLR)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tol", type=int, default=2, help="pixel tolerance for val F1")
    ap.add_argument("--val-every", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="use only N train/val images (smoke tests)")
    ap.add_argument("--synth-version", type=int, default=1, help="1: local blur/noise band (original); 2: multiplier-only optics")
    ap.add_argument("--synth-only", type=int, default=0, help="train ONLY on N procedural synthetic images (val stays real)")
    ap.add_argument("--init", default="", help="initialise weights from <out>/<run>/best.pt (e.g. a synth-only run)")
    ap.add_argument("--train-frac", type=float, default=1.0, help="fraction of real training images (low-data experiments)")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--predict-only", action="store_true", help="skip training, predict with best.pt")
    ap.add_argument("--predict-sets", default="crack500/test,deepcrack/test,cfd/test")
    return ap.parse_args(argv)


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def _worker_init(i):
    s = torch.initial_seed() % 2**32
    random.seed(s + i)
    np.random.seed((s + i) % 2**32)


def amp_dtype():
    if not torch.cuda.is_available():
        return None
    # bf16 only where it is native (Ampere+: A100, L4, G4); T4 emulates it slowly -> fp16 + GradScaler
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


@torch.no_grad()
def predict_maps(model, ds, device, dtype):
    """Yields (id, prob map cropped to original size) for every item of a non-train CrackDataset."""
    model.eval()
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    for b in loader:
        x = b["image"].to(device)
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            logits = model(x)
        prob = torch.sigmoid(logits.float())[0, 0].cpu().numpy()
        valid = b["valid"][0, 0].numpy() > 0
        h, w = int(valid[:, 0].sum()), int(valid[0].sum())
        yield b["id"][0], prob[:h, :w], b["mask"][0, 0].numpy()[:h, :w] > 0.5


def validate(model, ds, device, dtype, tol):
    counts = [image_counts(p, g, tol, i) for i, p, g in predict_maps(model, ds, device, dtype)]
    return aggregate(counts, threshold=0.5).summary


def build_synth_fn(version: int = 1):
    from functools import partial

    from .synth_cracks import paste_random_cracks

    return partial(paste_random_cracks, version=version)


def main(argv=None):
    args = parse_args(argv)
    seed_all(args.seed)
    run = Path(args.out) / args.name
    run.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = None if args.no_amp else amp_dtype()
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    pre = parse_config(args.pre)
    aug = parse_aug(args.aug)

    model = build_model(args.arch).to(device)
    print(f"[{args.name}] arch={args.arch} ({n_params(model):.1f}M params) loss={args.loss} pre={pre.name} "
          f"synth_p={args.synth_p} device={device} amp={dtype}")
    (run / "config.json").write_text(json.dumps({**vars(args), "pre_cfg": pre.to_dict(), "aug_cfg": aug.to_dict(),
                                                  "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}, indent=2))

    if not args.predict_only:
        train_pairs = list_pairs("crack500", "train")
        val_pairs = list_pairs("crack500", "val")
        if args.limit:
            train_pairs, val_pairs = train_pairs[: args.limit], val_pairs[: max(2, args.limit // 4)]
        if args.train_frac < 1.0:
            k = max(8, int(round(args.train_frac * len(train_pairs))))
            train_pairs = sorted(random.Random(args.seed).sample(train_pairs, k))
            print(f"low-data: {k} of {len(list_pairs('crack500', 'train'))} real training images")
        if args.synth_only:
            from .datasets import pairs_in_dir
            from .paths import DATA
            from .synth_cracks import make_dataset

            sdir = DATA / f"synth_{args.synth_only}"
            make_dataset(args.synth_only, sdir, seed=args.seed)
            train_pairs = pairs_in_dir(sdir)
            print(f"synthetic-only training: {len(train_pairs)} procedural images from {sdir}")
        synth_fn = build_synth_fn(args.synth_version) if args.synth_p > 0 else None
        # each dataloader worker caches its own copy of the decoded train set (~1.3 GB for Crack500):
        # cap workers by RAM so 6 workers on a 12.7 GB T4 VM can't get OOM-killed (seen 2 Dec, exit 137)
        try:
            ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
            cap = max(1, int((ram_gb - 4) / 2.0))
            if args.workers > cap:
                print(f"workers {args.workers} -> {cap} (RAM {ram_gb:.0f} GB)")
                args.workers = cap
        except (ValueError, OSError, AttributeError):
            pass
        train_ds = CrackDataset(train_pairs, train=True, crop=args.crop, pre=pre, aug=aug, synth_fn=synth_fn, synth_p=args.synth_p)
        val_ds = CrackDataset(val_pairs, train=False, pre=pre, pad=args.pad)
        loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True, num_workers=args.workers, drop_last=True,
                            pin_memory=device.type == "cuda", persistent_workers=args.workers > 0,
                            worker_init_fn=_worker_init)
        steps_per_epoch = max(1, len(loader))
        total = args.epochs * steps_per_epoch
        warm = min(steps_per_epoch, total // 10)

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        if args.sched == "poly":
            floor = 1e-6 / args.lr
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(floor, 1 - s / total))
        else:
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
        scaler = torch.amp.GradScaler(enabled=dtype == torch.float16)
        loss_fn = get_loss(args.loss)

        start_epoch, best, history = 0, -1.0, []
        ckpt_path = run / "last.pt"
        if args.init and not ckpt_path.exists():
            init = Path(args.out) / args.init / "best.pt"
            model.load_state_dict(torch.load(init, map_location=device, weights_only=False)["model"])
            print(f"initialised from {init}")
        if ckpt_path.exists():
            ck = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            scaler.load_state_dict(ck["scaler"])
            start_epoch, best, history = ck["epoch"] + 1, ck["best"], ck["history"]
            print(f"resumed from epoch {start_epoch} (best val ODS {best:.4f})")
            if not (run / "best.pt").exists():
                # Resumed on a fresh VM from a mirrored last.pt: the old best weights are gone, so pick the
                # best among the remaining epochs (otherwise no best.pt may ever be written).
                print("best.pt missing: re-selecting best over the remaining epochs")
                best = -1.0

        for epoch in range(start_epoch, args.epochs):
            model.train()
            t0, run_loss = time.time(), 0.0
            for b in loader:
                x = b["image"].to(device, non_blocking=True)
                y = b["mask"].to(device, non_blocking=True)
                v = b["valid"].to(device, non_blocking=True)
                with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                    logits = model(x)
                loss = loss_fn(logits.float(), y, v)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                run_loss += loss.item()
            row = {"epoch": epoch, "loss": run_loss / steps_per_epoch, "lr": sched.get_last_lr()[0],
                   "train_s": time.time() - t0}
            if (epoch + 1) % args.val_every == 0 or epoch == args.epochs - 1:
                vs = validate(model, val_ds, device, dtype, args.tol)
                row.update({f"val_{k}": vs[k] for k in ("f1", "precision", "recall", "miou", "ODS", "OIS")})
                if vs["ODS"] > best:
                    best = vs["ODS"]
                    torch.save({"model": model.state_dict(), "epoch": epoch, "val": vs, "args": vars(args)}, run / "best.pt")
                    row["best"] = True
            history.append(row)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "epoch": epoch, "best": best, "history": history},
                       run / "last.tmp")
            (run / "last.tmp").replace(ckpt_path)  # atomic: a disconnect mid-save can't corrupt last.pt
            pd.DataFrame(history).to_csv(run / "history.csv", index=False)
            msg = " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items())
            print(msg, flush=True)
            write_status(run, "training", epoch=epoch, epochs=args.epochs, best=best)

    # ---- predict with best weights
    best_path = run / "best.pt"
    if not best_path.exists():
        raise SystemExit(f"no best.pt in {run}")
    ck = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    write_status(run, "predicting", epoch=ck["epoch"], epochs=args.epochs, best=ck["val"]["ODS"])

    # Operating threshold for the binary masks = ODS threshold on the *validation* set (never on test).
    val_pairs = list_pairs("crack500", "val")[: (max(2, args.limit // 4) if args.limit else None)]
    val_eval = aggregate([image_counts(p, g, args.tol, i) for i, p, g in
                          predict_maps(model, CrackDataset(val_pairs, train=False, pre=pre, cache=False, pad=args.pad), device, dtype)],
                         threshold=None)
    thr = val_eval.summary["ODS_thr"]
    print(f"best.pt from epoch {ck['epoch']}: val ODS {val_eval.summary['ODS']:.4f} at threshold {thr:.2f}")
    metrics = {"run": args.name, "best_epoch": ck["epoch"], "threshold": thr, "val": val_eval.summary, "test": {}}

    for spec in args.predict_sets.split(","):
        ds_name, split = spec.split("/")
        try:
            pairs = list_pairs(ds_name, split)
        except FileNotFoundError:
            print(f"  skip {spec} (not downloaded)")
            continue
        if args.limit:
            pairs = pairs[: args.limit]
        out_bin, out_prob = run / "preds" / ds_name, run / "probs" / ds_name
        out_bin.mkdir(parents=True, exist_ok=True)
        out_prob.mkdir(parents=True, exist_ok=True)
        ds = CrackDataset(pairs, train=False, pre=pre, cache=False, pad=args.pad)
        t0, counts = time.time(), []
        for i, prob, gt in predict_maps(model, ds, device, dtype):
            cv2.imwrite(str(out_prob / f"{i}.png"), np.round(prob * 255).astype(np.uint8))
            cv2.imwrite(str(out_bin / f"{i}.png"), ((prob >= thr) * 255).astype(np.uint8))
            counts.append(image_counts(prob, gt, args.tol, i))
        res = aggregate(counts, threshold=thr)
        metrics["test"][ds_name] = res.summary
        ms = (time.time() - t0) / max(1, len(pairs)) * 1000
        print(f"  {spec}: n={len(pairs)} F1={res.summary['f1']:.4f} ODS={res.summary['ODS']:.4f} "
              f"OIS={res.summary['OIS']:.4f} mIoU={res.summary['miou']:.4f} ({ms:.0f} ms/img)")
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # One bundle the queue runner downloads (everything except weights).
    with tarfile.open(run / "outputs.tmp", "w:gz") as tar:
        for name in ("config.json", "history.csv", "metrics.json", "preds", "probs"):
            if (run / name).exists():
                tar.add(run / name, arcname=name)
    (run / "outputs.tmp").replace(run / "outputs.tgz")
    write_status(run, "done", epoch=ck["epoch"], epochs=args.epochs, best=val_eval.summary["ODS"])


def write_status(run: Path, state: str, **kw):
    st = {"state": state, "updated": time.strftime("%Y-%m-%d %H:%M:%S"), **kw}
    (run / "status.tmp").write_text(json.dumps(st))
    (run / "status.tmp").replace(run / "status.json")


if __name__ == "__main__":
    main()
