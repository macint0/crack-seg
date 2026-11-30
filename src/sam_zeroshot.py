"""Zero-shot crack segmentation with SAM 3.1 (Meta, "Segment Anything with Concepts"), no fine-tuning.

SAM 3 accepts a short noun phrase as a prompt and returns every instance of that concept. We prompt
with "crack" (optionally an ensemble of phrasings) and turn the instances into
    score map  = per-pixel max over instances of (instance score x binary instance mask) -> ODS / OIS
    binary     = union of instances with score >= 0.5, mask prob >= 0.5 (SAM defaults) -> P / R / F1
No threshold is tuned on our data: that is what makes it zero-shot.

    python -m src.sam_zeroshot --name sam3_crack --weights /content/weights/sam3.1 --prompts "crack"
    python -m src.sam_zeroshot --name sam3_ens   --weights ... --prompts "crack" "concrete crack" "pavement crack"

Runs on Colab (GPU). Writes to <out>/<name>/{preds,probs}/<ds>/ + metrics.json + outputs.tgz, i.e. the
same contract as train_unet.py, so the queue runner handles it identically. Resumable per image:
already-written predictions are skipped after a disconnect.
"""
from __future__ import annotations

import argparse
import json
import tarfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .datasets import list_pairs, load_pair
from .metrics import aggregate, image_counts
from .paths import CHECKPOINTS


def load_sam3(weights: str, device):
    try:
        from transformers import Sam3Model, Sam3Processor
    except ImportError:  # Colab images may ship an older transformers
        import importlib
        import subprocess
        import sys

        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.57"], check=True)
        import transformers

        importlib.reload(transformers)
        from transformers import Sam3Model, Sam3Processor

    proc = Sam3Processor.from_pretrained(weights)
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8 else torch.float32
    model = Sam3Model.from_pretrained(weights, torch_dtype=dtype).to(device).eval()
    return proc, model


@torch.no_grad()
def predict(img_bgr: np.ndarray, prompts: list[str], proc, model, device, inst_thr=0.5, mask_thr=0.5, debug=False):
    from PIL import Image

    rgb = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    h, w = img_bgr.shape[:2]
    score = np.zeros((h, w), np.float32)
    binary = np.zeros((h, w), bool)
    n_inst = 0
    for text in prompts:
        inputs = proc(images=rgb, text=text, return_tensors="pt").to(device)
        if model.dtype != torch.float32:
            inputs = {k: (v.to(model.dtype) if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in inputs.items()}
        out = model(**inputs)
        res = proc.post_process_instance_segmentation(
            out, threshold=0.05, mask_threshold=mask_thr, target_sizes=[(h, w)])[0]
        masks, scores = res.get("masks"), res.get("scores")
        if masks is None or len(scores) == 0:
            continue
        m = masks.cpu().numpy().astype(bool)          # binary instance masks (prob >= mask_thr)
        s = scores.float().cpu().numpy()
        if debug:
            print(f"    '{text}': {len(s)} instances, scores {np.round(np.sort(s)[::-1][:6], 2).tolist()}, "
                  f"areas % {[round(100 * mi.mean(), 1) for mi in m[np.argsort(-s)][:6]]}", flush=True)
        for mi, si in zip(m, s):
            score[mi] = np.maximum(score[mi], si)      # score map = best instance confidence covering the pixel
            if si >= inst_thr:
                binary |= mi
                n_inst += 1
    return score, binary, n_inst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default=str(CHECKPOINTS))
    ap.add_argument("--weights", default="facebook/sam3.1")
    ap.add_argument("--prompts", nargs="+", default=["crack"])
    ap.add_argument("--datasets", default="crack500/test,deepcrack/test,cfd/test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tol", type=int, default=2)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    run = Path(args.out) / args.name
    run.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    import transformers

    (run / "config.json").write_text(json.dumps({**vars(args), "method": "sam3_zeroshot", "transformers": transformers.__version__,
                                                 "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"}, indent=2))
    proc, model = load_sam3(args.weights, device)
    print(f"[{args.name}] SAM 3 loaded from {args.weights} on {device}, prompts={args.prompts}", flush=True)
    metrics = {"run": args.name, "prompts": args.prompts, "test": {}}
    total = sum(len(list_pairs(*s.split("/"))[: args.limit or None]) for s in args.datasets.split(","))
    done = 0
    for spec in args.datasets.split(","):
        ds, split = spec.split("/")
        pairs = list_pairs(ds, split)[: args.limit or None]
        ob, op = run / "preds" / ds, run / "probs" / ds
        ob.mkdir(parents=True, exist_ok=True)
        op.mkdir(parents=True, exist_ok=True)
        counts, t0, n_empty = [], time.time(), 0
        for ip, mp in pairs:
            img, gt = load_pair(ip, mp)
            fb, fp = ob / f"{ip.stem}.png", op / f"{ip.stem}.png"
            if fb.exists() and fp.exists():          # resume
                score = cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
                binary = cv2.imread(str(fb), cv2.IMREAD_GRAYSCALE) > 127
            else:
                score, binary, n = predict(img, args.prompts, proc, model, device, debug=args.debug)
                n_empty += n == 0
                cv2.imwrite(str(fp), np.round(score * 255).astype(np.uint8))
                cv2.imwrite(str(fb), (binary * 255).astype(np.uint8))
            counts.append((image_counts(binary.astype(np.float32), gt, args.tol, ip.stem),
                           image_counts(score, gt, args.tol, ip.stem)))
            done += 1
            if done % 50 == 0:
                st = {"state": "running", "epoch": done - 1, "epochs": total, "best": -1,
                      "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
                (run / "status.json").write_text(json.dumps(st))
                print(f"  {ds}: {done}/{total}  {(time.time() - t0) / max(1, len(counts)):.2f}s/img", flush=True)
        rb = aggregate([c[0] for c in counts], threshold=0.5).summary
        rp = aggregate([c[1] for c in counts], threshold=None).summary
        rb.update(ODS=rp["ODS"], OIS=rp["OIS"], ODS_thr=rp["ODS_thr"], images_without_instances=int(n_empty))
        metrics["test"][ds] = rb
        print(f"  {spec}: F1={rb['f1']:.4f} P={rb['precision']:.4f} R={rb['recall']:.4f} ODS={rb['ODS']:.4f} "
              f"OIS={rb['OIS']:.4f} no-instance images={n_empty}", flush=True)
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with tarfile.open(run / "outputs.tmp", "w:gz") as tar:
        for name in ("config.json", "metrics.json", "preds", "probs"):
            tar.add(run / name, arcname=name)
    (run / "outputs.tmp").replace(run / "outputs.tgz")
    (run / "status.json").write_text(json.dumps({"state": "done", "epoch": total - 1, "epochs": total, "best": -1,
                                                 "updated": time.strftime("%Y-%m-%d %H:%M:%S")}))


if __name__ == "__main__":
    main()
