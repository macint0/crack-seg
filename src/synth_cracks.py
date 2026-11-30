"""Procedural synthetic cracks with exact masks.

A crack is generated in four stages, each a separate function so the report can show them:

1. GEOMETRY   centre-lines as polylines
     * random_walk_crack : branching random walk with directional persistence, occasional kinks
                           and recursive side branches (single / branching cracks)
     * voronoi_network   : jittered Voronoi edges with fractal midpoint displacement
                           (map / alligator / shrinkage cracking)
2. WIDTH      per-vertex width: log-normal base width x smooth 1-D noise x tapered tips;
              branches start thinner than the parent at the junction
3. HEIGHT     distance field to the centre-line (with nearest-vertex labels -> local width) turns
              the polylines into a V-groove depth map; fBm perturbs the radius so edges are rough
4. SHADING    the depth map is a height field: Lambert shading from a random light direction
              (one wall lit, the other in shadow) x ambient occlusion x darkening of the crack floor,
              then optical blur + sensor noise matched to the background.

Everything is rendered at SS x supersampling and area-downsampled, so the mask (coverage >= 0.5)
is exact at the output resolution - no hand-labelling error at all.

Backgrounds: `concrete_texture` (procedural: fBm + aggregate + pores + stains + illumination
gradient) or any real image (online pasting onto training images via `paste_random_cracks`).
Optional unlabelled distractors (saw-cut joints, stains, cast shadows) act as hard negatives.

    python -m src.synth_cracks --n 2000 --out data/synth          # dataset of image + mask PNGs
    python -m src.synth_cracks --gallery                          # figures -> results/synth/
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

SS = 2  # supersampling factor


# ============================================================================ utilities
def fbm(h: int, w: int, rng: np.random.Generator, octaves: int = 5, base: int = 4, persistence: float = 0.55) -> np.ndarray:
    """Fractal value noise in [-1, 1] (sum of upsampled random grids)."""
    out = np.zeros((h, w), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        gh, gw = max(2, int(base * 2**o * h / max(h, w))), max(2, int(base * 2**o * w / max(h, w)))
        grid = rng.standard_normal((gh, gw)).astype(np.float32)
        out += amp * cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
        total += amp
        amp *= persistence
    out /= total
    return np.clip(out / (np.abs(out).max() + 1e-6), -1, 1)


def smooth_noise_1d(n: int, rng: np.random.Generator, scale: float) -> np.ndarray:
    """Smooth 1-D noise of length n, correlation length ~scale samples, values ~N(0,1)."""
    k = max(2, int(n / max(scale, 1)) + 2)
    pts = rng.standard_normal(k)
    x = np.linspace(0, k - 1, n)
    return np.interp(x, np.arange(k), pts)


# ============================================================================ 1. geometry
@dataclass
class Polyline:
    pts: np.ndarray          # (N, 2) float, (x, y) in output pixels
    width: np.ndarray        # (N,) local full width in output pixels


@dataclass
class CrackParams:
    kind: str = "auto"                    # 'walk' | 'voronoi' | 'auto'
    width_median: float = 4.0             # px, log-normal median of the base width
    width_sigma: float = 0.6              # log-normal sigma
    width_min: float = 1.0
    width_max: float = 30.0
    tortuosity: float = 0.25              # random-walk heading noise (rad / step^0.5)
    branch_rate: float = 0.006            # branches per step
    depth_contrast: tuple = (0.35, 0.85)  # darkening of the crack floor (min, max)
    roughness: float = 0.25               # edge roughness (relative radius jitter)
    blur: tuple = (0.4, 1.0)              # optical blur sigma range (px)
    optics: str = "local"                 # v1 'local': blur + add noise in a band around the crack (shortcut cue!)
                                          # v2 'multiplier': blur only the crack's shading multiplier, add no noise,
                                          #    so the background texture keeps its own blur/noise statistics


def _densify(pts: np.ndarray, step: float = 1.0) -> np.ndarray:
    seg = np.diff(pts, axis=0)
    d = np.hypot(seg[:, 0], seg[:, 1])
    s = np.concatenate([[0], np.cumsum(d)])
    if s[-1] == 0:
        return pts
    t = np.arange(0, s[-1], step)
    return np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], 1)


def _taper(n: int, rng, tip_frac=(0.08, 0.25), start_open=False) -> np.ndarray:
    """Width envelope: ~1 in the middle, decaying to a fine tip at the ends."""
    x = np.linspace(0, 1, n)
    a, b = rng.uniform(*tip_frac), rng.uniform(*tip_frac)
    env = np.ones(n)
    if not start_open:
        env *= np.clip(x / a, 0, 1) ** 0.6
    env *= np.clip((1 - x) / b, 0, 1) ** 0.6
    return 0.15 + 0.85 * env


def random_walk_crack(h: int, w: int, rng: np.random.Generator, p: CrackParams, base_width: float,
                      start=None, heading=None, length=None, depth: int = 0) -> list[Polyline]:
    """Branching random walk with heading persistence (mean-reverting to the main direction)."""
    diag = math.hypot(h, w)
    if start is None:
        if rng.random() < 0.65:   # enter from a border, heading inwards
            side = rng.integers(4)
            pos = {0: (rng.uniform(0, w), -2), 1: (w + 2, rng.uniform(0, h)),
                   2: (rng.uniform(0, w), h + 2), 3: (-2, rng.uniform(0, h))}[side]
            to_c = math.atan2(h / 2 - pos[1], w / 2 - pos[0])
            heading = to_c + rng.normal(0, 0.6)
        else:
            pos = (rng.uniform(0.15, 0.85) * w, rng.uniform(0.15, 0.85) * h)
            heading = rng.uniform(0, 2 * math.pi)
        start = pos
    length = length or rng.uniform(0.5, 1.4) * diag
    step = 2.0
    n = int(length / step)
    theta0, theta = heading, heading
    pts = [np.array(start, float)]
    branches = []
    for i in range(n):
        theta += 0.08 * (theta0 - theta) + rng.normal(0, p.tortuosity * math.sqrt(step / 2))
        if rng.random() < 0.015:  # kink: cracks deflect around aggregate
            theta += rng.choice([-1, 1]) * rng.uniform(0.3, 0.9)
        nxt = pts[-1] + step * np.array([math.cos(theta), math.sin(theta)])
        pts.append(nxt)
        if not (-20 < nxt[0] < w + 20 and -20 < nxt[1] < h + 20):
            break
        if depth < 2 and rng.random() < p.branch_rate:
            branches.append((nxt.copy(), theta + rng.choice([-1, 1]) * rng.uniform(0.35, 1.1), i))
    pts = np.array(pts)
    # fine-scale jaggedness on top of the walk
    jag = np.stack([smooth_noise_1d(len(pts), rng, 3), smooth_noise_1d(len(pts), rng, 3)], 1) * 0.6
    pts = pts + jag
    wid = base_width * _taper(len(pts), rng, start_open=depth > 0) * np.exp(0.25 * smooth_noise_1d(len(pts), rng, 25))
    out = [Polyline(pts, np.clip(wid, p.width_min * 0.5, p.width_max))]
    for bpos, bhead, idx in branches:
        bw = max(p.width_min, wid[min(idx, len(wid) - 1)] * rng.uniform(0.35, 0.7))
        out += random_walk_crack(h, w, rng, p, bw, start=tuple(bpos), heading=bhead,
                                 length=rng.uniform(0.1, 0.45) * diag, depth=depth + 1)
    return out


def _midpoint_displace(a: np.ndarray, b: np.ndarray, rng, rough: float, levels: int = 5) -> np.ndarray:
    """Fractal polyline between a and b: each level inserts jittered midpoints (vectorised)."""
    pts = np.stack([a, b]).astype(np.float64)
    for _ in range(levels):
        p0, p1 = pts[:-1], pts[1:]
        d = p1 - p0
        L = np.hypot(d[:, 0], d[:, 1])[:, None] + 1e-9
        nrm = np.stack([-d[:, 1], d[:, 0]], 1) / L
        mid = (p0 + p1) / 2 + nrm * rng.normal(0, rough, (len(d), 1)) * L
        out = np.empty((len(pts) + len(mid), 2))
        out[0::2], out[1::2] = pts, mid
        pts = out
    return pts


def voronoi_network(h: int, w: int, rng: np.random.Generator, p: CrackParams, base_width: float) -> list[Polyline]:
    """Map cracking: Voronoi cell boundaries, fractally jittered, a random subset kept."""
    from scipy.spatial import Voronoi

    n_seeds = int(rng.integers(6, 22))
    margin = 0.3
    seeds = np.stack([rng.uniform(-margin, 1 + margin, n_seeds * 2) * w, rng.uniform(-margin, 1 + margin, n_seeds * 2) * h], 1)
    vor = Voronoi(seeds)
    keep_p = rng.uniform(0.55, 0.9)
    out = []
    for (i, j) in vor.ridge_vertices:
        if i < 0 or j < 0 or rng.random() > keep_p:
            continue
        a, b = vor.vertices[i], vor.vertices[j]
        if max(abs(a[0] - w / 2), abs(b[0] - w / 2)) > w or max(abs(a[1] - h / 2), abs(b[1] - h / 2)) > h:
            continue
        pts = _midpoint_displace(a, b, rng, rough=0.12)
        pts = _densify(pts, 1.5)
        if len(pts) < 3:
            continue
        wid = base_width * rng.uniform(0.6, 1.2) * np.exp(0.3 * smooth_noise_1d(len(pts), rng, 20))
        wid *= 0.35 + 0.65 * np.clip(np.minimum(np.linspace(0, 1, len(pts)), np.linspace(1, 0, len(pts))) / 0.1, 0, 1) ** 0.3
        out.append(Polyline(pts, np.clip(wid, p.width_min * 0.5, p.width_max)))
    return out


def sample_geometry(h: int, w: int, rng: np.random.Generator, p: CrackParams) -> list[Polyline]:
    kind = p.kind if p.kind != "auto" else ("voronoi" if rng.random() < 0.2 else "walk")
    base = float(np.clip(rng.lognormal(math.log(p.width_median), p.width_sigma), p.width_min, p.width_max))
    if kind == "voronoi":
        return voronoi_network(h, w, rng, p, base * 0.6)
    return random_walk_crack(h, w, rng, p, base)


# ============================================================================ 2+3. width -> depth field
def depth_field(lines: list[Polyline], h: int, w: int, rng: np.random.Generator, roughness: float,
                ss: int = SS) -> tuple[np.ndarray, np.ndarray]:
    """Rasterise centre-lines at ss x resolution and return (depth in [0,1], groove radius map) at ss-res.

    depth(x) = (1 - r)^0.7 with r = dist(x, centre-line) / (local half-width * edge jitter), 0 outside.
    The nearest-centre-line-sample label from distanceTransformWithLabels gives the local width."""
    H, W = h * ss, w * ss
    center = np.full((H, W), 255, np.uint8)
    width_img = np.zeros((H, W), np.float32)
    for pl in lines:
        pts = _densify(pl.pts * ss, 0.7)
        if len(pts) < 2:
            continue
        # width per densified sample (nearest original vertex along arc length)
        src = _densify(pl.pts * ss, 0.7)
        idx = np.linspace(0, len(pl.width) - 1, len(src))
        wd = np.interp(idx, np.arange(len(pl.width)), pl.width) * ss
        xi = np.round(pts[:, 0]).astype(int)
        yi = np.round(pts[:, 1]).astype(int)
        ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        center[yi[ok], xi[ok]] = 0
        width_img[yi[ok], xi[ok]] = np.maximum(width_img[yi[ok], xi[ok]], wd[: len(pts)][ok])
    if (center == 0).sum() == 0:
        z = np.zeros((H, W), np.float32)
        return z, z
    dist, labels = cv2.distanceTransformWithLabels(center, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(center == 0)              # raster order == label order (1-based)
    local_w = width_img[ys, xs][labels - 1]
    small = fbm(max(8, H // 4), max(8, W // 4), rng, octaves=3, base=max(4, W // 160))
    jitter = 1.0 + roughness * cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
    radius = np.maximum(local_w / 2.0 * jitter, 0.35 * ss)
    r = dist / radius
    depth = (np.clip(1 - r, 0, None) ** 0.7).astype(np.float32)
    return depth, radius.astype(np.float32)


# ============================================================================ 4. shading / compositing
@dataclass
class Rendered:
    image: np.ndarray        # uint8 BGR
    mask: np.ndarray         # bool, exact
    depth: np.ndarray = field(repr=False, default=None)    # output-res depth (for figures)
    shading: np.ndarray = field(repr=False, default=None)


def shade_and_composite(bg: np.ndarray, depth_ss: np.ndarray, radius_ss: np.ndarray, rng: np.random.Generator,
                        p: CrackParams, ss: int = SS) -> Rendered:
    h, w = bg.shape[:2]
    # height field: deeper for wider cracks (depth ~ radius), units of ss-pixels
    height = -depth_ss * np.clip(radius_ss, 0, 40 * ss) * rng.uniform(0.8, 2.0)
    gx = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3) / 8
    az, el = rng.uniform(0, 2 * math.pi), rng.uniform(math.radians(25), math.radians(65))
    L = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)], np.float32)
    nz = 1.0 / np.sqrt(gx**2 + gy**2 + 1)
    lambert = np.clip((-gx * L[0] - gy * L[1] + L[2]) * nz, 0, None) / L[2]  # 1 on flat ground
    contrast = rng.uniform(*p.depth_contrast)
    ao = 1 - contrast * depth_ss ** 0.8                                       # floor darkness / occlusion
    mult_ss = lambert * ao
    coverage_ss = (depth_ss > 0).astype(np.float32)

    # area-downsample to output resolution
    mult = cv2.resize(mult_ss, (w, h), interpolation=cv2.INTER_AREA)
    cov = cv2.resize(coverage_ss, (w, h), interpolation=cv2.INTER_AREA)
    depth = cv2.resize(depth_ss, (w, h), interpolation=cv2.INTER_AREA)
    mask = cov >= 0.5

    img = bg.astype(np.float32)
    if img.ndim == 2:
        img = img[..., None]
    floor_tint = np.array([rng.uniform(0.85, 1.0), rng.uniform(0.9, 1.0), 1.0], np.float32)[: img.shape[2]]
    tint = 1 + (floor_tint - 1) * depth[..., None]
    if p.optics == "multiplier":
        sigma = rng.uniform(*p.blur)
        mult = cv2.GaussianBlur(mult, (0, 0), sigma)
        tint = cv2.GaussianBlur(tint, (0, 0), sigma)
        if tint.ndim == 2:
            tint = tint[..., None]
        out = img * mult[..., None] * tint
        floor = depth > 0.3
        out[floor] *= np.where(rng.random(int(floor.sum())) < 0.15, rng.uniform(0.85, 1.15), 1.0)[:, None]
        out = np.clip(out, 0, 255).astype(np.uint8)
        if bg.ndim == 2:
            out = out[..., 0]
        return Rendered(out, mask, depth, mult)
    out = img * mult[..., None] * tint
    # debris speckle on the crack floor
    floor = depth > 0.3
    out[floor] *= np.where(rng.random(int(floor.sum())) < 0.15, rng.uniform(0.7, 1.3), 1.0)[:, None]
    # optics: blur only around the crack (background keeps its own sharpness) + matched sensor noise
    sigma = rng.uniform(*p.blur)
    blurred = cv2.GaussianBlur(out, (0, 0), sigma)
    if blurred.ndim == 2:
        blurred = blurred[..., None]
    near = cv2.dilate(cov, np.ones((5, 5), np.uint8))[..., None]
    out = near * blurred + (1 - near) * out
    noise_sigma = _noise_level(bg)
    nz = near[..., 0] > 0
    out[nz] += rng.normal(0, noise_sigma, (int(nz.sum()), out.shape[2])).astype(np.float32)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if bg.ndim == 2:
        out = out[..., 0]
    return Rendered(out, mask, depth, mult)


def _noise_level(img: np.ndarray) -> float:
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(g.astype(np.float32), cv2.CV_32F)
    return float(np.clip(np.median(np.abs(lap)) / 6, 0.5, 6))


# ============================================================================ backgrounds + distractors
def _illumination(g: np.ndarray, rng) -> np.ndarray:
    h, w = g.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = rng.uniform(0, 2 * math.pi)
    grad = (xx / w - 0.5) * math.cos(ang) + (yy / h - 0.5) * math.sin(ang)
    return g * (1 + rng.uniform(0, 0.35) * grad)


def asphalt_texture(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Asphalt: angular stones (random convex polygons, raised) in dark binder, Lambert-shaded."""
    binder = rng.uniform(65, 105)
    albedo = np.full((h, w), binder, np.float32) + 6 * fbm(h, w, rng, octaves=5, base=6)
    height = np.zeros((h, w), np.float32)
    density = rng.uniform(1.0, 1.6)
    mean_r = rng.uniform(3, 8)
    n = int(density * h * w / (math.pi * mean_r**2) * 1.3)
    for _ in range(n):
        cx, cy = rng.uniform(-10, w + 10), rng.uniform(-10, h + 10)
        r = rng.gamma(3.0, mean_r / 3.0)
        k = int(rng.integers(5, 9))
        ang = np.sort(rng.uniform(0, 2 * math.pi, k))
        rad = r * rng.uniform(0.6, 1.0, k)
        pts = np.stack([cx + rad * np.cos(ang), cy + rad * np.sin(ang) * rng.uniform(0.6, 1)], 1).astype(np.int32)
        tone = float(np.clip(rng.normal(binder + rng.uniform(25, 70), 22), 50, 220))
        cv2.fillConvexPoly(albedo, pts, tone)
        cv2.fillConvexPoly(height, pts, float(r * 0.35))
    height = cv2.GaussianBlur(height, (0, 0), 1.2)
    gx, gy = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3) / 8
    az, el = rng.uniform(0, 2 * math.pi), rng.uniform(math.radians(30), math.radians(70))
    L = (math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el))
    shade = np.clip((-gx * L[0] - gy * L[1] + L[2]) / np.sqrt(gx**2 + gy**2 + 1), 0.5, None) / L[2]
    shade = 1 + 0.6 * (shade - 1)
    g = albedo * shade
    g += rng.normal(0, rng.uniform(2, 6), g.shape)
    g = np.clip(_illumination(g, rng), 0, 255)
    tint = np.array([rng.uniform(0.95, 1.05), rng.uniform(0.97, 1.03), rng.uniform(0.95, 1.06)], np.float32)
    return np.clip(g[..., None] * tint, 0, 255).astype(np.uint8)


def background_texture(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    return asphalt_texture(h, w, rng) if rng.random() < 0.5 else concrete_texture(h, w, rng)


def concrete_texture(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Procedural concrete: fBm mottling + fine sand grain + subtle aggregate + pores + stains + illumination."""
    base = rng.uniform(85, 185)
    g = np.full((h, w), base, np.float32)
    g += rng.uniform(5, 18) * fbm(h, w, rng, octaves=6, base=3)
    g += rng.uniform(4, 10) * cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 0.7)  # sand
    # aggregate: small blurred blobs, low contrast (concrete surface shows few exposed stones)
    agg = np.zeros((h, w), np.float32)
    n_agg = int(h * w / rng.uniform(300, 1500))
    xs, ys = rng.uniform(0, w, n_agg), rng.uniform(0, h, n_agg)
    rs = rng.gamma(2.0, rng.uniform(0.6, 1.5), n_agg)
    vals = rng.normal(0, rng.uniform(5, 15), n_agg)
    for x, y, r, v in zip(xs, ys, rs, vals):
        cv2.ellipse(agg, (int(x), int(y)), (max(1, int(r)), max(1, int(r * rng.uniform(0.5, 1)))),
                    rng.uniform(0, 180), 0, 360, float(v), -1)
    g += cv2.GaussianBlur(agg, (0, 0), 1.2)
    # pores: small dark holes
    for _ in range(int(h * w / rng.uniform(800, 4000))):
        cv2.circle(g, (int(rng.uniform(0, w)), int(rng.uniform(0, h))), int(rng.integers(1, 3)), base * 0.55, -1)
    # stains: low-frequency darker blotches
    if rng.random() < 0.5:
        st = np.clip(fbm(h, w, rng, octaves=3, base=2), 0, 1)
        g *= 1 - rng.uniform(0.1, 0.35) * st
    # illumination gradient + vignette
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = rng.uniform(0, 2 * math.pi)
    grad = ((xx / w - 0.5) * math.cos(ang) + (yy / h - 0.5) * math.sin(ang))
    g *= 1 + rng.uniform(0, 0.35) * grad
    g += rng.normal(0, rng.uniform(1, 4), g.shape)
    g = np.clip(g, 0, 255)
    tint = np.array([rng.uniform(0.92, 1.05), rng.uniform(0.95, 1.03), rng.uniform(0.95, 1.08)], np.float32)
    return np.clip(g[..., None] * tint, 0, 255).astype(np.uint8)


def add_distractors(img: np.ndarray, rng: np.random.Generator, n: int = 1) -> np.ndarray:
    """Unlabelled crack look-alikes: saw-cut joints, oil stains, cast shadows."""
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    for _ in range(n):
        kind = rng.choice(["joint", "stain", "shadow"])
        layer = np.zeros((h, w), np.float32)
        if kind == "joint":  # straight, uniform-width groove
            if rng.random() < 0.5:
                x = int(rng.uniform(0.1, 0.9) * w)
                cv2.line(layer, (x, 0), (x + int(rng.normal(0, 8)), h), 1.0, int(rng.integers(3, 9)))
            else:
                y = int(rng.uniform(0.1, 0.9) * h)
                cv2.line(layer, (0, y), (w, y + int(rng.normal(0, 8))), 1.0, int(rng.integers(3, 9)))
            layer = cv2.GaussianBlur(layer, (0, 0), 1.0)
            out *= (1 - 0.55 * layer)[..., None]
        elif kind == "stain":
            st = np.clip(fbm(h, w, rng, octaves=4, base=3) - 0.3, 0, 1)
            out *= (1 - rng.uniform(0.2, 0.5) * st / (st.max() + 1e-6))[..., None]
        else:  # soft-edged cast shadow (a big polygon)
            pts = np.stack([rng.uniform(-0.2, 1.2, 4) * w, rng.uniform(-0.2, 1.2, 4) * h], 1).astype(np.int32)
            cv2.fillConvexPoly(layer, cv2.convexHull(pts), 1.0)
            layer = cv2.GaussianBlur(layer, (0, 0), rng.uniform(3, 12))
            out *= (1 - rng.uniform(0.25, 0.5) * layer)[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


# ============================================================================ public API
def render_cracks(bg: np.ndarray, rng: np.random.Generator, p: CrackParams = CrackParams(), n_cracks: int = 1) -> Rendered:
    """Render n cracks onto bg. Work is done inside the cracks' bounding box only (fast online use)."""
    h, w = bg.shape[:2]
    lines = []
    for _ in range(n_cracks):
        lines += sample_geometry(h, w, rng, p)
    if not lines:
        return Rendered(bg.copy(), np.zeros((h, w), bool), np.zeros((h, w), np.float32), np.ones((h, w), np.float32))
    allp = np.concatenate([pl.pts for pl in lines])
    m = int(max(pl.width.max() for pl in lines)) + 8
    x0, y0 = max(0, int(allp[:, 0].min()) - m), max(0, int(allp[:, 1].min()) - m)
    x1, y1 = min(w, int(allp[:, 0].max()) + m + 1), min(h, int(allp[:, 1].max()) + m + 1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return Rendered(bg.copy(), np.zeros((h, w), bool), np.zeros((h, w), np.float32), np.ones((h, w), np.float32))
    off = np.array([x0, y0], float)
    local = [Polyline(pl.pts - off, pl.width) for pl in lines]
    depth_ss, radius_ss = depth_field(local, y1 - y0, x1 - x0, rng, p.roughness)
    r = shade_and_composite(bg[y0:y1, x0:x1], depth_ss, radius_ss, rng, p)
    img, mask = bg.copy(), np.zeros((h, w), bool)
    depth, shading = np.zeros((h, w), np.float32), np.ones((h, w), np.float32)
    img[y0:y1, x0:x1], mask[y0:y1, x0:x1] = r.image, r.mask
    depth[y0:y1, x0:x1], shading[y0:y1, x0:x1] = r.depth, cv2.resize(r.shading, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    return Rendered(img, mask, depth, shading)


def synth_sample(h: int = 360, w: int = 640, seed: int | None = None, p: CrackParams = CrackParams(),
                 distractor_p: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """A fully procedural (image, mask) pair."""
    rng = np.random.default_rng(seed)
    bg = background_texture(h, w, rng)
    if rng.random() < distractor_p:
        bg = add_distractors(bg, rng, int(rng.integers(1, 3)))
    r = render_cracks(bg, rng, p, n_cracks=int(rng.choice([1, 1, 1, 2, 3])))
    return r.image, r.mask


# Width prior for pasting onto Crack500: Crack500 labels are wide (median local width ~15 px), the
# cross-dataset sets are thin (CFD ~2 px). Mix both so the model sees the whole range.
PASTE_PARAMS = [CrackParams(width_median=10.0, width_sigma=0.5), CrackParams(width_median=2.5, width_sigma=0.4, width_max=6)]


def paste_random_cracks(img: np.ndarray, mask: np.ndarray, rng: np.random.Generator | None = None,
                        max_cracks: int = 2, version: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Online augmentation: render 1..max_cracks synthetic cracks onto a real training image and
    OR their exact masks into the existing label. Used by CrackDataset(synth_fn=...).
    version 1: local blur + noise band around the crack (original); version 2: blur the shading
    multiplier only (no local image-statistics cue) - see CrackParams.optics."""
    from dataclasses import replace

    rng = rng or np.random.default_rng()
    p = PASTE_PARAMS[int(rng.random() < 0.4)]
    if version >= 2:
        p = replace(p, optics="multiplier")
    r = render_cracks(img, rng, p, n_cracks=int(rng.integers(1, max_cracks + 1)))
    return r.image, mask | r.mask


# ============================================================================ CLI: dataset + gallery
def _make_one(args):
    i, out, h, w, seed = args
    img, m = synth_sample(h, w, seed=seed * 1_000_003 + i)
    cv2.imwrite(str(out / "images" / f"synth_{i:05d}.png"), img)
    cv2.imwrite(str(out / "masks" / f"synth_{i:05d}.png"), (m * 255).astype(np.uint8))


def make_dataset(n: int, out_dir, h: int = 360, w: int = 640, seed: int = 0, workers: int = 0):
    """Write n procedural (image, mask) pairs to out_dir/{images,masks}; parallel, skips existing files."""
    import os
    from multiprocessing import Pool
    from pathlib import Path

    out = Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    todo = [(i, out, h, w, seed) for i in range(n) if not (out / "masks" / f"synth_{i:05d}.png").exists()]
    if not todo:
        return
    with Pool(workers or os.cpu_count()) as pool:
        for k, _ in enumerate(pool.imap_unordered(_make_one, todo, chunksize=8)):
            if k % 500 == 0:
                print(f"  synth {k}/{len(todo)}", flush=True)


def gallery(out_dir=None, seed: int = 7):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .paths import RESULTS

    out_dir = out_dir or RESULTS / "synth"
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w = 360, 640
    rng = np.random.default_rng(seed)
    p = CrackParams(width_median=5)

    # --- pipeline stages for one crack
    bg = concrete_texture(h, w, rng)
    lines = random_walk_crack(h, w, rng, p, 6.0)
    depth_ss, radius_ss = depth_field(lines, h, w, rng, p.roughness)
    r = shade_and_composite(bg, depth_ss, radius_ss, rng, p)
    fig, ax = plt.subplots(2, 3, figsize=(16, 6.5))
    ax = ax.ravel()
    ax[0].imshow(np.full((h, w), 255), cmap="gray", vmin=0, vmax=255)
    for pl in lines:
        ax[0].plot(pl.pts[:, 0], pl.pts[:, 1], lw=0.8)
    ax[0].set_xlim(0, w); ax[0].set_ylim(h, 0); ax[0].set_title("1  centre-lines (branching random walk)")
    for pl in lines:
        sc = ax[1].scatter(pl.pts[:, 0], pl.pts[:, 1], c=pl.width, s=1, cmap="turbo", vmin=0, vmax=8)
    ax[1].set_xlim(0, w); ax[1].set_ylim(h, 0); ax[1].set_title("2  width profile (taper x 1-D noise)")
    fig.colorbar(sc, ax=ax[1], fraction=0.03)
    ax[2].imshow(r.depth, cmap="magma"); ax[2].set_title("3  depth field (rough-edged V-groove)")
    ax[3].imshow(r.shading, cmap="gray", vmin=0.3, vmax=1.3); ax[3].set_title("4  shading: Lambert x occlusion")
    ax[4].imshow(cv2.cvtColor(r.image, cv2.COLOR_BGR2RGB)); ax[4].set_title("5  composite on procedural concrete")
    ax[5].imshow(r.mask, cmap="gray"); ax[5].set_title("6  exact mask (coverage >= 0.5 at 2x SS)")
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "pipeline_stages.png", dpi=130)
    plt.close(fig)

    # --- sample grid: procedural backgrounds
    fig, ax = plt.subplots(4, 4, figsize=(18, 10))
    for k, a in enumerate(ax.ravel()):
        if k % 2 == 0:
            img, m = synth_sample(h, w, seed=seed * 100 + k)
            a.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            a.set_title(f"synthetic #{k // 2}", fontsize=9)
        else:
            a.imshow(m, cmap="gray")
            a.set_title("mask", fontsize=9)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "samples_procedural.png", dpi=110)
    plt.close(fig)

    # --- online pasting onto real Crack500 training images
    try:
        from .datasets import list_pairs, load_pair

        pairs = list_pairs("crack500", "train")
        fig, ax = plt.subplots(3, 3, figsize=(16, 9))
        for row in range(3):
            img, m = load_pair(*pairs[int(rng.integers(len(pairs)))])
            img2, m2 = paste_random_cracks(img, m, rng)
            ax[row, 0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); ax[row, 0].set_title("real Crack500 image")
            ax[row, 1].imshow(cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)); ax[row, 1].set_title("+ pasted synthetic crack(s)")
            vis = np.zeros((*m.shape, 3), np.uint8)
            vis[m] = (255, 255, 255)
            vis[m2 & ~m] = (255, 80, 0)
            ax[row, 2].imshow(vis); ax[row, 2].set_title("label: real (white) + synthetic (orange)")
            for a in ax[row]:
                a.axis("off")
        fig.tight_layout()
        fig.savefig(out_dir / "samples_pasted.png", dpi=110)
        plt.close(fig)
    except FileNotFoundError:
        pass
    print(f"gallery -> {out_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=0, help="number of procedural samples to write")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gallery", action="store_true")
    args = ap.parse_args()
    if args.n:
        from .paths import DATA

        make_dataset(args.n, args.out or DATA / "synth", seed=args.seed)
    if args.gallery or not args.n:
        gallery()


if __name__ == "__main__":
    main()
