"""Render consistent figures from a saved experiment run."""

import csv
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
from scipy.ndimage import uniform_filter

from .__main__ import flat_mask
from . import protocol as cfg

BLUE = "#17658b"
ORANGE = "#a54316"
INK = "#243340"
LABELS = {"hubble_deep_field": "Hubble deep field", "colorwheel": "Color wheel"}


def display_name(name):
    return LABELS.get(name, name.capitalize())


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig, path):
    fig.savefig(path, dpi=180, facecolor="white", bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


def gray(ax, pixels):
    ax.imshow(np.clip(pixels, 0, 1), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_axis_off()


def comparison(figs, arrays, held):
    cols = ("reference", "observed", "tikhonov", "tv")
    fig, axes = plt.subplots(3, 4, figsize=(7.6, 5.65), layout="constrained")
    for i, name in enumerate(cfg.BASELINE):
        case = next(r for r in held if r["image"] == name and float(r["sigma"]) == .05)
        for j, key in enumerate(cols):
            ax = axes[i, j]
            gray(ax, arrays[name][key])
            score = f"{float(case[key+'_psnr_db']):.2f} dB" if key != "reference" else display_name(name)
            ax.set_title(f"{display_name(key)}\n{score}" if i == 0 else score, fontsize=9)
    save(fig, figs / "high_noise_reconstructions.png")


def moon_regions(figs, pixels, regions):
    truth = pixels["reference"]
    flat = flat_mask(truth)
    e_t = (np.clip(pixels["tikhonov"], 0, 1) - truth)**2
    e_v = (np.clip(pixels["tv"], 0, 1) - truth)**2
    delta = e_t-e_v
    scale = float(np.quantile(np.abs(delta), .99))
    share = next(float(r["share_of_drop"]) for r in regions if r["image"] == "moon"
                 and r["region"] == "lowest_gradient" and float(r["fraction"]) == .5)
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.55), layout="constrained")
    gray(axes[0], truth)
    axes[0].set_title("Moon reference")
    gray(axes[1], truth)
    overlay = np.zeros((*flat.shape, 4))
    overlay[flat] = (0.03, .47, .70, .72)
    axes[1].imshow(overlay, interpolation="nearest")
    axes[1].set_title(f"Lowest-gradient half\n{share:.1%} of net SSE reduction")
    im = axes[2].imshow(delta, cmap="RdBu", norm=TwoSlopeNorm(0, -scale, scale),
                        interpolation="nearest")
    axes[2].set_axis_off()
    axes[2].set_title("Squared error reduction\nTikhonov minus TV")
    colorbar = fig.colorbar(im, ax=axes[2], fraction=.047, pad=.025)
    colorbar.ax.tick_params(labelsize=7)
    save(fig, figs / "moon_regions.png")

    fig, ax = plt.subplots(figsize=(2.15, 2.15))
    gray(ax, truth)
    ax.imshow(overlay, interpolation="nearest")
    fig.subplots_adjust(left=0, bottom=0, right=1, top=1)
    save(fig, figs / "moon_mask.png")


def paired_gains(figs, held):
    names = list(cfg.BASELINE) + list(cfg.ADDITIONAL)
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.5), sharey=True, sharex=True, layout="constrained")
    ymin = len(names)-.45
    for ax, sigma in zip(axes, cfg.NOISE, strict=True):
        group = {r["image"]: float(r["delta_psnr_db"]) for r in held if float(r["sigma"]) == sigma}
        delta = [group[name] for name in names]
        colors = [BLUE if v >= 0 else ORANGE for v in delta]
        ax.axvline(0, color="#65747d", lw=1)
        ax.hlines(range(len(names)), 0, delta, colors=colors, alpha=.6)
        ax.scatter(delta, range(len(names)), color=colors, zorder=3, s=21)
        ax.axhline(2.5, color="#d3dce1", lw=1, ls="--")
        ax.set_yticks(range(len(names)), [display_name(name) for name in names])
        ax.set_ylim(ymin, -.55)
        ax.grid(axis="x", alpha=.18)
        ax.set_title(rf"Noise $\sigma={sigma:g}$")
        ax.set_xlabel("TV minus Tikhonov PSNR (dB)")
    save(fig, figs / "held_out_psnr_differences.png")


def paired_repeats(figs, data):
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.6, 2.85), layout="constrained",
                                      gridspec_kw={"width_ratios": [1.6, 1]})
    for ax, names, title in ((left, list(cfg.BASELINE), "All three images"),
                             (right, ["page", "astronaut"], "Page and Astronaut, magnified")):
        for i, name in enumerate(names):
            vals = [float(r["delta_psnr_db"]) for r in data if r["image"] == name]
            jitter = np.linspace(-.18, .18, len(vals))
            ax.scatter(vals, i+jitter, c=[BLUE if v >= 0 else ORANGE for v in vals], s=20, alpha=.8)
            ax.scatter([np.mean(vals)], [i], marker="D", color=INK, s=26, zorder=4)
        ax.axvline(0, color="#65747d", lw=1)
        ax.set_yticks(range(len(names)), [display_name(n) for n in names])
        ax.set_ylim(len(names)-.45, -.55)
        ax.set_title(title)
        ax.set_xlabel("TV minus Tikhonov PSNR (dB)")
        ax.grid(axis="x", alpha=.18)
    save(fig, figs / "paired_noise_draws.png")


def convergence(figs, output):
    fig, ax = plt.subplots(figsize=(5.6, 2.45), layout="constrained")
    history = json.loads((output / "moon_admm.json").read_text())
    for k, label, color in (("primal_ratio", "Primal residual", BLUE),
                            ("dual_ratio", "Dual residual", ORANGE)):
        ax.semilogy([d["iteration"] for d in history], [d[k] for d in history], label=label, color=color)
    ax.axhline(1, ls="--", color="#65747d", lw=1, label="Stopping threshold")
    ax.set(xlabel="Iteration", ylabel="Residual / tolerance")
    ax.legend(frameon=False, ncol=3, fontsize=8)
    ax.grid(alpha=.18)
    save(fig, figs / "moon_admm.png")


def astronaut_crops(figs, arrays):
    truth = arrays["reference"]
    edge_size = 51
    dy, dx = np.gradient(truth)
    xx, yy, xy = (uniform_filter(z, size=edge_size) for z in (dx**2, dy**2, dx*dy))
    direction = np.hypot(xx-yy, 2*xy)
    texture = (xx+yy-direction)/2
    half = edge_size//2
    eligible = np.zeros(truth.shape, dtype=bool)
    eligible[half:-half, half:-half] = True
    edge = np.unravel_index(np.argmax(np.where(eligible, direction, -np.inf)), truth.shape)
    y, x = np.indices(truth.shape)
    eligible &= (np.abs(y-edge[0]) >= edge_size) | (np.abs(x-edge[1]) >= edge_size)
    fine = np.unravel_index(np.argmax(np.where(eligible, texture, -np.inf)), truth.shape)
    fig, axes = plt.subplots(2, 3, figsize=(4.8, 3.4), layout="constrained")
    for i, (label, location) in enumerate((("Strong edge", edge), ("Fine detail", fine))):
        y, x = location
        region = np.s_[y-half:y+half+1, x-half:x+half+1]
        for j, name in enumerate(("reference", "tikhonov", "tv")):
            gray(axes[i, j], arrays[name][region])
            if i == 0:
                axes[i, j].set_title(display_name(name))
        axes[i, 0].text(-.05, .5, label, va="center", ha="right", rotation=90,
                        transform=axes[i, 0].transAxes)
    save(fig, figs / "astronaut_detail.png")


def build_figures(output):
    output = Path(output)
    figs = output / "figures"
    figs.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "text.color": INK})
    arrays = {}
    for name in cfg.BASELINE:
        with np.load(output / "arrays" / f"{name}_high.npz", allow_pickle=False) as case:
            arrays[name] = dict(case)
    held = read_rows(output / "held_out.csv")
    comparison(figs, arrays, held)
    moon_regions(figs, arrays["moon"], read_rows(output / "regions.csv"))
    paired_gains(figs, held)
    paired_repeats(figs, read_rows(output / "noise_repeats.csv"))
    convergence(figs, output)
    astronaut_crops(figs, arrays["astronaut"])
