"""Genetic programming of the classical filter chain with DEAP (after Nishikawa et al. 2012, who
evolved sequences of image filters for concrete crack detection).

An individual is a tree of image filters. Leaves are the input image (and a flattened copy);
internal nodes are unary filters (median, Gaussian, black-hat/top-hat, open/close/erode/dilate,
Sobel magnitude, Laplacian, CLAHE, illumination flattening, inversion) and pixel-wise binary
operators (add, absolute difference, subtract, max, min). The tree outputs a crack score map;
a FIXED back end (normalise -> Otsu -> small-blob removal) turns it into a mask, so evolution
only searches the enhancement part - the same split as the hand-designed chain in classical.py.

Fitness = mean 2-px-tolerant F1 over a fixed subset of Crack500 *train* images at half resolution,
minus a small parsimony penalty per node. Validation F1 (Crack500 val subset) is logged per
generation for the best individual so over-fitting is visible.

    python -m src.deap_evolve --name gp_s0 --pop 200 --gens 120 --seed 0      # long overnight run
    python -m src.deap_evolve --name gp_s0 --apply                           # best tree -> test sets

Robustness: population + hall of fame + RNG state are pickled to results/runs/<name>/checkpoint.pkl
every --ckpt-every generations; rerunning the same command resumes. status.json is rewritten
each generation (generation, best train/val F1, best tree, ETA).
"""
from __future__ import annotations

import argparse
import json
import operator
import pickle
import random
import time
from functools import partial
from multiprocessing import Pool

import cv2
import numpy as np
from deap import algorithms, base, creator, gp, tools

from .datasets import list_pairs, load_pair
from .metrics import image_counts
from .paths import RESULTS
from .preprocess import flatten_illumination

# ======================================================================= primitive set
# Images are float32 in [0, 1]. Every primitive must be total (no NaN/inf, same shape out).


def _u8(x):
    return np.clip(x * 255, 0, 255).astype(np.uint8)


def _f(x):
    return x.astype(np.float32) / 255.0


def _se(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def med3(x): return _f(cv2.medianBlur(_u8(x), 3))
def med5(x): return _f(cv2.medianBlur(_u8(x), 5))
def gauss1(x): return cv2.GaussianBlur(x, (0, 0), 1.0)
def gauss2(x): return cv2.GaussianBlur(x, (0, 0), 2.0)
def blackhat5(x): return cv2.morphologyEx(x, cv2.MORPH_BLACKHAT, _se(5))
def blackhat11(x): return cv2.morphologyEx(x, cv2.MORPH_BLACKHAT, _se(11))
def blackhat21(x): return cv2.morphologyEx(x, cv2.MORPH_BLACKHAT, _se(21))
def tophat11(x): return cv2.morphologyEx(x, cv2.MORPH_TOPHAT, _se(11))
def open3(x): return cv2.morphologyEx(x, cv2.MORPH_OPEN, _se(3))
def close3(x): return cv2.morphologyEx(x, cv2.MORPH_CLOSE, _se(3))
def close7(x): return cv2.morphologyEx(x, cv2.MORPH_CLOSE, _se(7))
def erode3(x): return cv2.erode(x, _se(3))
def dilate3(x): return cv2.dilate(x, _se(3))
def sobel(x): return np.clip(np.hypot(cv2.Sobel(x, cv2.CV_32F, 1, 0), cv2.Sobel(x, cv2.CV_32F, 0, 1)) / 4, 0, 1)
def lap(x): return np.clip(np.abs(cv2.Laplacian(x, cv2.CV_32F, ksize=3)) / 4, 0, 1)
def clahe(x): return _f(cv2.createCLAHE(2.0, (8, 8)).apply(_u8(x)))
def flatten(x): return _f(flatten_illumination(_u8(x), "median", 41))
def invert(x): return 1.0 - x
def stretch(x):
    lo, hi = np.percentile(x, (1, 99))
    return np.clip((x - lo) / (hi - lo + 1e-6), 0, 1).astype(np.float32)


def add(a, b): return np.clip(a + b, 0, 1)
def sub(a, b): return np.clip(a - b, 0, 1)
def absdiff(a, b): return np.abs(a - b)
def pmax(a, b): return np.maximum(a, b)
def pmin(a, b): return np.minimum(a, b)
def mean2(a, b): return (a + b) * 0.5


UNARY = [med3, med5, gauss1, gauss2, blackhat5, blackhat11, blackhat21, tophat11, open3, close3, close7,
         erode3, dilate3, sobel, lap, clahe, flatten, invert, stretch]
BINARY = [add, sub, absdiff, pmax, pmin, mean2]


def make_pset() -> gp.PrimitiveSet:
    pset = gp.PrimitiveSet("CHAIN", 2)       # ARG0 = gray image, ARG1 = illumination-flattened gray
    pset.renameArguments(ARG0="img", ARG1="flat")
    for f in UNARY:
        pset.addPrimitive(f, 1)
    for f in BINARY:
        pset.addPrimitive(f, 2)
    return pset


PSET = make_pset()
creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMax)

# ======================================================================= back end + fitness
MIN_AREA = 30  # at half resolution


def backend(score: np.ndarray) -> np.ndarray:
    """Fixed: normalise -> Otsu -> remove small components. Returns bool mask."""
    s = score.astype(np.float32)
    hi = np.percentile(s, 99.5)
    if not np.isfinite(hi) or hi <= 1e-6:
        return np.zeros(s.shape, bool)
    u8 = np.clip(s / hi * 255, 0, 255).astype(np.uint8)
    t, b = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= MIN_AREA
    keep[0] = False
    return keep[lab]


_DATA = {}


def _load_subset(split: str, n: int, scale: float, seed: int):
    pairs = list_pairs("crack500", split)
    idx = random.Random(seed).sample(range(len(pairs)), min(n, len(pairs)))
    out = []
    for i in idx:
        img, m = load_pair(*pairs[i])
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if scale != 1:
            g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            m = cv2.resize(m.astype(np.uint8), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        flat = flatten_illumination(g, "median", 41)
        out.append((_f(g), _f(flat), m))
    return out


def _init_worker(n_train, n_val, scale, seed):
    _DATA["train"] = _load_subset("train", n_train, scale, seed)
    _DATA["val"] = _load_subset("val", n_val, scale, seed + 1)


def _f1_on(func, data, tol=1):
    tp_p = n_p = tp_g = n_g = 0
    f1s = []
    for g, flat, m in data:
        try:
            s = func(g, flat)
            if not isinstance(s, np.ndarray) or s.shape != g.shape or not np.isfinite(s).all():
                return 0.0
        except Exception:
            return 0.0
        pred = backend(s).astype(np.float32)
        c = image_counts(pred, m, tol)
        k = 49  # threshold 0.5 on a binary map
        p = c.tp_pred[k] / c.np_[k] if c.np_[k] else 0.0
        r = c.tp_gt[k] / c.ng if c.ng else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f1s))


def evaluate(ind, split="train", parsimony=0.002):
    func = gp.compile(ind, PSET)
    f1 = _f1_on(func, _DATA[split])
    return (f1 - parsimony * len(ind),) if split == "train" else (f1,)


def eval_val(ind_str):
    ind = creator.Individual.from_string(ind_str, PSET)
    return evaluate(ind, "val")[0]


# ======================================================================= evolution
def build_toolbox(pool):
    tb = base.Toolbox()
    tb.register("expr", gp.genHalfAndHalf, pset=PSET, min_=1, max_=4)
    tb.register("individual", tools.initIterate, creator.Individual, tb.expr)
    tb.register("population", tools.initRepeat, list, tb.individual)
    tb.register("evaluate", evaluate)
    tb.register("select", tools.selTournament, tournsize=4)
    tb.register("mate", gp.cxOnePoint)
    tb.register("expr_mut", gp.genFull, min_=0, max_=2)
    tb.register("mutate", gp.mutUniform, expr=tb.expr_mut, pset=PSET)
    limit = gp.staticLimit(key=operator.attrgetter("height"), max_value=8)
    tb.decorate("mate", limit)
    tb.decorate("mutate", limit)
    tb.register("map", pool.map)
    return tb



def _replace(tmp, dst, tries: int = 20):
    """os.replace with retries: on Windows a scanner/indexer can briefly lock the target (WinError 5/32)."""
    for i in range(tries):
        try:
            tmp.replace(dst)
            return
        except PermissionError:
            time.sleep(0.5 * (i + 1))
    tmp.replace(dst)


def write_status(run, **kw):
    kw["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (run / "status.tmp").write_text(json.dumps(kw, indent=1))
    _replace(run / "status.tmp", run / "status.json")


def evolve(args):
    run = RESULTS / "runs" / args.name
    run.mkdir(parents=True, exist_ok=True)
    ck_path = run / "checkpoint.pkl"
    (run / "config.json").write_text(json.dumps({"method": "deap_gp", **vars(args),
                                                 "primitives": [f.__name__ for f in UNARY + BINARY]}, indent=2))
    pool = Pool(args.workers, initializer=_init_worker, initargs=(args.n_train, args.n_val, args.scale, args.seed))
    tb = build_toolbox(pool)
    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("max", np.max)
    stats.register("avg", np.mean)
    stats.register("size", lambda _: 0)

    if ck_path.exists():
        ck = pickle.loads(ck_path.read_bytes())
        pop, hof, start, log = ck["pop"], ck["hof"], ck["gen"] + 1, ck["log"]
        random.setstate(ck["rng"])
        print(f"resumed {args.name} at generation {start}")
    else:
        random.seed(args.seed)
        np.random.seed(args.seed)
        pop = tb.population(n=args.pop)
        hof = tools.HallOfFame(5)
        start, log = 0, []
        fits = tb.map(tb.evaluate, pop)
        for ind, fit in zip(pop, fits):
            ind.fitness.values = fit
        hof.update(pop)

    t0 = time.time()
    for gen in range(start, args.gens):
        tg = time.time()
        offspring = algorithms.varAnd(tb.select(pop, len(pop) - args.elite), tb, cxpb=0.6, mutpb=0.3)
        invalid = [ind for ind in offspring if not ind.fitness.valid]
        for ind, fit in zip(invalid, tb.map(tb.evaluate, invalid)):
            ind.fitness.values = fit
        pop = tools.selBest(pop, args.elite) + offspring      # elitism
        hof.update(pop)
        best = hof[0]
        val_f1 = pool.apply(eval_val, (str(best),))
        rec = {"gen": gen, "best_fit": best.fitness.values[0], "best_val_f1": val_f1, "best_size": len(best),
               "avg_fit": float(np.mean([i.fitness.values[0] for i in pop])), "sec": time.time() - tg, "best": str(best)}
        log.append(rec)
        print(f"gen {gen:3d}  best {rec['best_fit']:.4f}  val F1 {val_f1:.4f}  size {len(best):2d}  "
              f"avg {rec['avg_fit']:.4f}  {rec['sec']:.0f}s", flush=True)
        done_gens = gen - start + 1
        eta = (time.time() - t0) / done_gens * (args.gens - gen - 1)
        write_status(run, state="running", gen=gen, gens=args.gens, best_train_fit=rec["best_fit"],
                     best_val_f1=val_f1, best=str(best), eta_min=round(eta / 60, 1))
        if (gen + 1) % args.ckpt_every == 0 or gen == args.gens - 1:
            tmp = run / "checkpoint.tmp"
            tmp.write_bytes(pickle.dumps({"pop": pop, "hof": hof, "gen": gen, "log": log, "rng": random.getstate()}))
            _replace(tmp, ck_path)
            (run / "history.json").write_text(json.dumps(log, indent=0))
    pool.close()
    (run / "best_tree.txt").write_text("\n".join(f"{i.fitness.values[0]:.4f}\t{len(i)}\t{i}" for i in hof))
    write_status(run, state="done", gen=args.gens - 1, gens=args.gens, best=str(hof[0]),
                 best_train_fit=hof[0].fitness.values[0], best_val_f1=log[-1]["best_val_f1"] if log else None)
    return hof


# ======================================================================= apply best tree to test sets
def _apply_one(job):
    ip, mp, tree, name, ds = job
    func = gp.compile(creator.Individual.from_string(tree, PSET), PSET)
    img, _ = load_pair(ip, mp)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    # evolved at half resolution: run at half res, upsample the score map
    gs = cv2.resize(g, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    s = func(_f(gs), _f(flatten_illumination(gs, "median", 41)))
    s = np.nan_to_num(s.astype(np.float32))
    b = backend(s)
    s = cv2.resize(s, (w, h), interpolation=cv2.INTER_LINEAR)
    b = cv2.resize(b.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    hi = np.percentile(s, 99.5)
    cv2.imwrite(str(RESULTS / "probs" / name / ds / f"{ip.stem}.png"), np.clip(s / (hi + 1e-6) * 255, 0, 255).astype(np.uint8))
    cv2.imwrite(str(RESULTS / name / ds / f"{ip.stem}.png"), (b * 255).astype(np.uint8))


def apply_best(args):
    run = RESULTS / "runs" / args.name
    ck = pickle.loads((run / "checkpoint.pkl").read_bytes())
    tree = str(ck["hof"][0])
    print("best tree:", tree)
    for spec in args.datasets.split(","):
        ds, split = spec.split("/")
        (RESULTS / args.name / ds).mkdir(parents=True, exist_ok=True)
        (RESULTS / "probs" / args.name / ds).mkdir(parents=True, exist_ok=True)
        jobs = [(ip, mp, tree, args.name, ds) for ip, mp in list_pairs(ds, split)]
        with Pool(args.workers) as p:
            p.map(_apply_one, jobs, chunksize=8)
    from .evaluate import build_table, evaluate_method

    for spec in args.datasets.split(","):
        ds, split = spec.split("/")
        s = evaluate_method(args.name, ds, split)
        print(f"{args.name:16s} {ds:10s} P={s['precision']:.3f} R={s['recall']:.3f} F1={s['f1']:.3f} "
              f"mIoU={s['miou']:.3f} ODS={s['ODS']:.3f} OIS={s['OIS']:.3f}")
    build_table()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--pop", type=int, default=200)
    ap.add_argument("--gens", type=int, default=120)
    ap.add_argument("--elite", type=int, default=4)
    ap.add_argument("--n-train", type=int, default=48)
    ap.add_argument("--n-val", type=int, default=32)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--ckpt-every", type=int, default=2)
    ap.add_argument("--apply", action="store_true", help="apply the best tree to the test sets and evaluate")
    ap.add_argument("--datasets", default="crack500/test,deepcrack/test,cfd/test")
    args = ap.parse_args()
    if args.apply:
        apply_best(args)
    else:
        evolve(args)


if __name__ == "__main__":
    main()
