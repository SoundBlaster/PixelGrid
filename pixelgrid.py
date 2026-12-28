#!/usr/bin/env python3
"""Recover a low-resolution sprite from enlarged pixel art.

    python pixelgrid.py input.jpg -o sprite.png --preview 12
    python pixelgrid.py input.jpg -o fine.png --detail --colors 32
    python pixelgrid.py input.jpg -o sprite.png --grid 80x80 --mode adaptive

Requires Python >=3.10, Pillow >=9.1, NumPy >=1.23, SciPy >=1.9.
The image is assumed to contain whole cells, with the outer frame fixed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates


def edge_maps(rgba):
    """At index k, measure the jump between source samples k-1 and k."""
    a = rgba.astype(np.float32)
    a[..., :3] *= a[..., 3:] / 255  # invisible RGB must not affect the grid
    for axis in (1, 0):
        jumps = np.abs(np.diff(a, axis=axis)).max(axis=-1)
        # Suppress noise and prevent a white backdrop from dominating the vote.
        edges = np.clip(jumps - 8, 0, 60)
        if axis == 0:
            edges = edges.T
        yield np.pad(edges, ((0, 0), (1, 1)))


def estimate(edges):
    """Find the common period, favoring the fundamental over its harmonics."""
    length = edges.shape[1] - 1
    signal = edges[:, :length].sum(0, dtype=np.float64)
    spectrum = np.abs(np.fft.rfft(signal)) / max(1, signal.sum())
    freq = np.arange(4, length // 3 + 1)
    if not freq.size or np.count_nonzero(signal) < 3:
        return None, 0.
    # A small frequency penalty breaks ties on perfectly sharp pixel art.
    score = spectrum[freq] / freq**0.10
    n = int(freq[np.argmax(score)])
    if spectrum[n] >= .46 or len(freq) < 4:
        return n, float(spectrum[n])

    # Drifting boundaries spread the fundamental across a band of frequencies.
    # Sum strip amplitudes, avoiding cancellation between different phases.
    chunks = np.array_split(edges[:, :-1], min(96, edges.shape[0]), axis=0)
    signals = np.stack([s.sum(0, dtype=np.float64) for s in chunks])
    local = np.abs(np.fft.rfft(signals, axis=1)).sum(0) / signal.sum()
    # Smooth over a relative bandwidth, then take the weighted mean period.
    log_f = np.linspace(np.log(4), np.log(freq[-1]), 500)
    smooth = gaussian_filter1d(np.interp(np.exp(log_f), freq, local[freq]),
                               .04 / (log_f[1]-log_f[0]), mode="nearest")
    k = round(np.exp(log_f[smooth.argmax()]))
    band = np.arange(max(3, round(k*.8)), min(round(k*1.2), len(local)-1)+1)
    power = local[band]
    weight = np.maximum(0, power - np.percentile(power, 20))**1.5
    if weight.sum() < 1e-9:
        return None, 0.
    n = round(1. / np.average(1. / band, weights=weight))
    return min(n, length // 3), float(max(0, power.max() - np.median(local[freq])))


def alignment(edges, n):
    """Fraction of clipped edge weight within 0.12 cells of a regular line."""
    s = edges.sum(0, dtype=np.float64)
    phase = np.arange(len(s)) * n / (len(s)-1)
    return float(s[np.abs(phase - np.rint(phase)) <= .12].sum() / max(s.sum(), 1))


def fit_axis(edges, count, strips, deform):
    """One monotone path per strip. Coordinates refer to source pixel edges.

    Each layer of the DP represents one grid line. A transition rewards a
    visible edge, penalizes a change in cell width and weakly resists overall
    displacement. Refit around a smoothed cross-strip prior for continuity.
    """
    length = edges.shape[1] - 1
    pitch = length / count
    base = np.linspace(0, length, count + 1)
    if not deform or count < 2:
        return np.broadcast_to(base, (strips, count + 1))

    cuts = np.rint(np.linspace(0, edges.shape[0], strips + 1)).astype(int)
    rows = np.add.reduceat(edges, cuts[:-1], axis=0) / np.diff(cuts)[:, None]
    rows = gaussian_filter(rows, (.65, max(.55, .0625 * pitch)), mode="nearest")
    evidence = rows / (rows + 5.)
    radius = max(2, int(np.ceil(min(2.25 * pitch, 64))))
    offset = np.arange(-radius, radius + 1)
    candidates = np.rint(base).astype(int)[:, None] + offset
    nstates = offset.size
    row_idx = np.arange(strips)
    links = np.empty((count+1, strips, nstates), dtype=np.int16)
    # Only two distinct integer step sizes occur between nominal positions.
    transitions = {}
    for step in np.unique(np.diff(candidates[:, radius])):
        gap = step + offset[None, :] - offset[:, None]
        penalty = 6. * (gap / pitch - 1.)**2
        penalty[(gap < pitch*.55) | (gap > pitch*1.50)] = np.inf
        transitions[step] = penalty

    def solve(prior=None):
        cost = np.full((strips, nstates), np.inf)
        cost[:, radius] = 0.
        for i in range(1, count + 1):
            x = candidates[i]
            step = x[radius] - candidates[i-1, radius]
            trial = cost[:, :, None] + transitions[step][None, :, :]
            links[i] = trial.argmin(axis=1)
            cost = trial.min(axis=1)
            cost += .002 * ((x - base[i])/pitch)**2
            cost -= evidence[:, x.clip(0, length)]
            if prior is not None:
                cost += 1.15 * ((x - prior[:, i, None])/pitch)**2
            cost[:, (x < 0) | (x > length)] = np.inf
        state = np.full(strips, radius)
        path = np.empty((strips, count+1))
        for i in range(count, 0, -1):
            path[:, i] = candidates[i, state]
            state = links[i, row_idx, state]
        path[:, 0] = 0
        return path

    path = solve()
    prior = gaussian_filter1d(path, 1.4, axis=0, mode="nearest")
    path = solve(prior)
    return gaussian_filter1d(path, .55, axis=0, mode="nearest")


def sample(rgba, xlines, ylines, factor=1):
    """4x4 median in the central 48%, interpolating positions across strips."""
    h, w = xlines.shape[0], ylines.shape[0]
    ih, iw = rgba.shape[:2]
    v, u = (np.indices((h*factor, w*factor), dtype=float) + .5) / factor
    # First approximate where each row and column lies in the source, then
    # evaluate the opposite family of lines at that location.
    def bounds(lines, at, along):
        left = np.floor(along)
        a, b = [map_coordinates(lines, [at-.5, left+d], order=1, mode="nearest")
                for d in (0, 1)]
        return a + (along-left)*(b-a), (b-a)/factor

    xc, _ = bounds(xlines, v, u)
    yc, _ = bounds(ylines, u, v)
    xc, dx = bounds(xlines, yc*h/ih, u)
    yc, dy = bounds(ylines, xc*w/iw, v)
    # Work in banded batches to limit the memory for high-resolution grids.
    out = np.empty((*u.shape, 4), dtype=np.uint8)
    offsets = (-.24, -.08, .08, .24)
    for start in range(0, len(u), 64):
        sl = slice(start, start+64)
        samples = []
        for fy in offsets:
            y = np.floor(yc[sl] + fy*dy[sl]).astype(int).clip(0, ih-1)
            for fx in offsets:
                x = np.floor(xc[sl] + fx*dx[sl]).astype(int).clip(0, iw-1)
                samples.append(rgba[y, x])
        out[sl] = np.median(samples, axis=0)
    out[..., 3] = np.where(out[..., 3] >= 128, 255, 0)
    out[out[..., 3] == 0] = 0
    return out


def recover(image, grid=None, mode="auto", detail=False, threshold=24):
    """Return a new RGBA array and diagnostics. Grid order is (width, height)."""
    rgba = np.array(ImageOps.exif_transpose(image).convert("RGBA"))
    height, width = rgba.shape[:2]
    rgba[rgba[..., 3] == 0] = 0
    ex, ey = edge_maps(rgba)
    estimates = [estimate(e) for e in (ex, ey)]
    if grid is None:
        if any(n is None or strength < .12 for n, strength in estimates):
            raise ValueError("No reliable period. Specify the base cell count with --grid WxH.")
        grid = tuple(n for n, _ in estimates)
    w, h = grid
    if not (0 < 2*w <= width and 0 < 2*h <= height):
        raise ValueError("Each base cell must span at least 2 source pixels per axis.")
    if detail and min(width/w, height/h) < 4:
        raise ValueError("--detail needs a base pitch of at least 4 pixels.")
    scores = [alignment(ex, w), alignment(ey, h)]
    deform = (mode == "adaptive" or (mode == "auto" and min(scores) < .86))
    xlines = fit_axis(ex, w, h, deform)
    ylines = fit_axis(ey, h, w, deform)
    rgb = sample(rgba, xlines, ylines)
    splits = 0
    if detail:
        # Preserve genuine half-cell features without amplifying JPEG texture.
        fine = sample(rgba, xlines, ylines, factor=2).reshape(h, 2, w, 2, 4)
        contrast = np.ptp(fine, axis=(1, 3)).max(axis=-1)
        mask = contrast >= threshold
        splits = int(mask.sum())
        rgb = np.where(mask[:, None, :, None, None], fine,
                       rgb[:, None, :, None, :]).reshape(2*h, 2*w, 4)
    report = dict(source=[width, height], grid=[w, h], pitch=[width/w, height/h],
                  fft_estimates=[n for n, strength in estimates],
                  fft_strength=[round(s, 4) for n, s in estimates],
                  edge_alignment=[round(s, 4) for s in scores],
                  mode="adaptive" if deform else "uniform", split_cells=splits,
                  output=[rgb.shape[1], rgb.shape[0]])
    return rgb, report


def indexed(rgba, colors=32, reference=None):
    """Deterministic, non-dithered PNG. Count a transparent entry if needed."""
    from scipy.spatial import cKDTree

    if not colors and reference is None:
        im = Image.fromarray(rgba)
        return im.convert("RGB") if rgba[..., 3].min() == 255 else im
    if reference is None and not 2 <= colors <= 256:
        raise ValueError("--colors must be 0 (off) or 2..256.")
    opaque = rgba[..., 3] == 255
    transparent = not opaque.all()
    pixels = rgba[opaque, :3]
    codes, inv, weight = np.unique(pixels, axis=0, return_inverse=True,
                                    return_counts=True)
    inv = inv.reshape(-1)
    n = colors - int(transparent)
    # Optional shared colors for several sprites in the same set.
    metric = np.array([1., 1.16, .88])
    if reference is not None:
        ref = np.asarray(reference.convert("RGBA"))
        swatches = np.unique(ref[ref[..., 3] >= 128, :3], axis=0)
        if not 1 <= len(swatches) <= 256 - int(transparent):
            raise ValueError("Palette needs 1..256 visible colors (255 with transparency).")
        inv = cKDTree(swatches*metric).query(codes*metric)[1][inv]
        codes = swatches
    elif len(codes) > n:
        # Farthest-point initialization retains small, contrasting features.
        # Lloyd iterations refine centroids using the pixel histogram.
        points = codes * metric
        centroids = np.empty((n, 3))
        distance = np.full(len(points), np.inf)
        priority = weight**.25
        pick = weight.argmax()
        for k in range(n):
            centroids[k] = points[pick]
            distance = np.minimum(distance, ((points - points[pick])**2).sum(1))
            pick = np.argmax(distance * priority)
        for _ in range(20):
            idx = cKDTree(centroids).query(points)[1]
            mass = np.bincount(idx, weight, minlength=n)
            new = centroids.copy()
            for c in range(3):
                total = np.bincount(idx, points[:, c]*weight, minlength=n)
                np.divide(total, mass, out=new[:, c], where=mass > 0)
            if np.max(np.abs(new-centroids)) < .02:
                break
            centroids = new
        codes = np.unique(np.rint(centroids / metric).clip(0, 255).astype('uint8'), axis=0)
        inv = cKDTree(codes*metric).query(points)[1][inv]
    indices = np.zeros(opaque.shape, dtype=np.uint8)
    indices[opaque] = inv + int(transparent)
    palette = ([0, 0, 0] if transparent else []) + codes.ravel().tolist()
    result = Image.fromarray(indices)
    result.putpalette(palette)
    if transparent:
        result.info["transparency"] = 0
    return result


def parse_grid(text):
    try:
        w, h = map(int, text.lower().replace("×", "x").split("x"))
        if min(w, h) > 0:
            return w, h
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Expected a positive WxH, e.g. 80x80")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output", type=Path, help="native PNG (default INPUT_grid.png)")
    p.add_argument("--grid", type=parse_grid, help="base cell count WxH, default FFT")
    p.add_argument("--mode", choices=("auto", "adaptive", "uniform"), default="auto",
                   help="fit drifting lines or assume uniform pitch (default auto)")
    palette = p.add_mutually_exclusive_group()
    palette.add_argument("--colors", type=int, default=32, help="palette cap 2..256, 0 disables (default 32)")
    palette.add_argument("--palette", type=Path, help="reuse visible colors from another PNG")
    p.add_argument("--detail", action="store_true",
                   help="double the output grid and preserve contrasting half-cell details")
    p.add_argument("--threshold", type=int, default=24, help="split contrast 1..255 (default 24)")
    p.add_argument("--preview", type=int, metavar="K", default=0,
                   help="also export a nearest-neighbor preview at K times the output size")
    p.add_argument("--report", type=Path, help="optional JSON diagnostics")
    args = p.parse_args()
    if not 1 <= args.threshold <= 255 or args.preview < 0:
        p.error("Use a threshold in 1..255 and a non-negative preview scale")
    src = args.input
    dst = args.output or src.with_name(src.stem + "_grid.png")
    if dst.suffix.lower() != ".png":
        p.error("Choose a .png output to avoid compression artifacts.")
    paths = [src, dst]
    if args.palette and src.resolve() != args.palette.resolve():
        paths.append(args.palette)
    if args.preview:
        preview = dst.with_name(f"{dst.stem}_{args.preview}x.png")
        paths.append(preview)
    if args.report:
        paths.append(args.report)
    if len(set(path.resolve() for path in paths)) < len(paths):
        p.error("Keep output paths distinct from inputs, palette and one another.")
    try:
        with Image.open(src) as image:
            rgba, stats = recover(image, args.grid, args.mode, args.detail, args.threshold)
        if args.palette:
            with Image.open(args.palette) as reference:
                output = indexed(rgba, reference=reference)
        else:
            output = indexed(rgba, args.colors)
        stats["colors"] = len(output.getcolors(maxcolors=output.width*output.height))
        if args.preview and output.width*output.height * args.preview**2 > 64_000_000:
            p.error("Preview exceeds 64 megapixels. Use a smaller scale.")
        output.save(dst, format="PNG", optimize=True)
        if args.preview:
            dims = (output.width * args.preview, output.height * args.preview)
            output.resize(dims, Image.Resampling.NEAREST).save(preview, optimize=True)
        message = json.dumps(stats, ensure_ascii=False, indent=2)
        if args.report:
            args.report.write_text(message+"\n", encoding="utf-8")
        print(message)
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
