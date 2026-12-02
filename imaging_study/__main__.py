"""Run the complete controlled study and save its numerical evidence."""

import argparse
import csv
from dataclasses import asdict
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path
import json
import platform
import statistics

import numpy as np
from PIL import Image
from skimage import data, transform, util
from skimage.metrics import structural_similarity

from . import protocol as cfg
from .checks import run_checks
from .solvers import ADMM, PeriodicBlur


def write_json(path, contents):
    path.write_text(json.dumps(contents, indent=2, allow_nan=False) + "\n")


def write_rows(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def reference(name):
    if name == "horse":
        # Decode the same bundled silhouette without the grayscale BLAS call.
        with files(data).joinpath("horse.png").open("rb") as stream, Image.open(stream) as png:
            pixels = np.asarray(png.convert("L"))
        image = util.img_as_float64(util.img_as_bool(pixels))
    else:
        image = util.img_as_float64(getattr(data, name)())
    if image.ndim == 3:
        image = np.einsum("...c,c->...", image, [0.2125, 0.7154, 0.0721])
    return transform.resize(image, cfg.SHAPE, order=1, mode="reflect",
                            anti_aliasing=True, preserve_range=True)


def observe(blurred, sigma, seed):
    return blurred + np.random.default_rng(seed).normal(0, sigma, blurred.shape)


def score(truth, estimate):
    x = np.clip(estimate, 0, 1)
    mse = np.mean((x - truth)**2)
    return {"psnr_db": float(-10*np.log10(mse)),
            "ssim": float(structural_similarity(truth, x, data_range=1, win_size=7))}


def solve(model, method, observation, weight, settings, *, trace=False):
    if method == "Tikhonov":
        return model.tikhonov(observation, weight)
    fit = model.tv(observation, weight, settings, trace=trace)
    if not fit.converged:
        raise RuntimeError(f"TV at lambda={weight:g} hit {settings.max_iterations} iterations")
    return fit


def tune(model, settings):
    validation = {}
    for name, seeds in cfg.VALIDATION.items():
        truth = reference(name)
        blurred = model.forward(truth)
        for sigma, seed in zip(cfg.NOISE, seeds, strict=True):
            validation[name, sigma] = truth, observe(blurred, sigma, seed)

    rows = []
    selected = {}
    for method, (lo, hi) in cfg.GRIDS.items():
        for sigma in cfg.NOISE:
            grid = list(np.geomspace(lo, hi, 5))
            factor = grid[1] / grid[0]
            estimates = {}
            for expansion in range(3):
                for weight in grid:
                    if weight in estimates:
                        continue
                    values = []
                    for name in cfg.VALIDATION:
                        truth, obs = validation[name, sigma]
                        fit = solve(model, method, obs, weight, settings)
                        scores = score(truth, fit.image)
                        rows.append({"image": name, "sigma": sigma, "method": method,
                                     "lambda": weight, "iterations": fit.iterations, **scores})
                        values.append(scores["psnr_db"])
                    estimates[weight] = statistics.mean(values)
                best = max(sorted(estimates), key=estimates.get)
                if min(estimates) < best < max(estimates):
                    break
                if expansion == 2:
                    raise RuntimeError(f"Validation optimum remains at an endpoint: {method}, {sigma}")
                grid.append(best / factor if best == min(estimates) else best * factor)
            selected[method, sigma] = float(best)
            print(f"Selected {method} at sigma={sigma:g}: lambda={best:.9g}", flush=True)
    return rows, selected


def flat_mask(truth, fraction=0.5):
    dy, dx = np.gradient(truth)
    magnitude = np.hypot(dx, dy)
    # Stable ranking makes an exact pixel count deterministic at a quantile tie.
    ranks = np.argsort(magnitude.ravel(), kind="stable")
    is_flat = np.zeros(truth.size, dtype=bool)
    is_flat[ranks[:round(truth.size * fraction)]] = True
    return is_flat.reshape(truth.shape)


def region_errors(truth, tikhonov, tv):
    a = (np.clip(tikhonov, 0, 1) - truth)**2
    b = (np.clip(tv, 0, 1) - truth)**2
    total = float((a - b).sum())
    rows = []
    for split in (0.4, 0.5, 0.6):
        flat = flat_mask(truth, split)
        paired = []
        for label, mask in (("lowest_gradient", flat), ("remaining", ~flat)):
            sse_t = float(a[mask].sum())
            sse_v = float(b[mask].sum())
            drop = sse_t - sse_v
            paired.append(drop)
            rows.append({"fraction": split, "region": label, "n_pixels": int(mask.sum()),
                         "sse_tikhonov": sse_t, "sse_tv": sse_v,
                         "sse_drop": drop, "whole_image_drop": total,
                         "share_of_drop": drop / total if abs(total) > 1e-12 else None})
        if not np.isclose(sum(paired), total, atol=1e-10, rtol=1e-12):
            raise RuntimeError("Region errors do not add to the full image error")
    return rows


def evaluate_case(model, name, truth, obs, sigma, seed, selected, settings, *, trace=False):
    t = solve(model, "Tikhonov", obs, selected["Tikhonov", sigma], settings)
    v = solve(model, "TV", obs, selected["TV", sigma], settings, trace=trace)
    row = {"image": name, "sigma": sigma, "seed": seed, "tv_iterations": v.iterations}
    for label, estimate in (("observed", obs), ("tikhonov", t.image), ("tv", v.image)):
        row.update({f"{label}_{metric}": value for metric, value in score(truth, estimate).items()})
    for key in ("psnr_db", "ssim"):
        row[f"delta_{key}"] = row[f"tv_{key}"] - row[f"tikhonov_{key}"]
    return row, t.image, v.image, v.history


def paired_summary(rows):
    groups = []
    for sigma in cfg.NOISE:
        subset = [row for row in rows if row["sigma"] == sigma]
        for group, selected in (("original_three", [r for r in subset if r["image"] in cfg.BASELINE]),
                                ("additional_twelve", [r for r in subset if r["image"] in cfg.ADDITIONAL]),
                                ("all_fifteen", subset)):
            psnr = [r["delta_psnr_db"] for r in selected]
            ssim = [r["delta_ssim"] for r in selected]
            groups.append({
                "group": group, "sigma": sigma, "n_images": len(selected),
                "mean_delta_psnr_db": statistics.mean(psnr),
                "median_delta_psnr_db": statistics.median(psnr),
                "tv_psnr_wins": sum(x > 0 for x in psnr),
                "mean_delta_ssim": statistics.mean(ssim),
                "median_delta_ssim": statistics.median(ssim),
                "tv_ssim_wins": sum(x > 0 for x in ssim),
                "mean_psnr_by_method": {m: statistics.mean(r[f"{m}_psnr_db"] for r in selected)
                                        for m in ("observed", "tikhonov", "tv")},
            })
    return groups


def repeat_summary(rows):
    output = []
    for name in cfg.BASELINE:
        values = [r["delta_psnr_db"] for r in rows if r["image"] == name]
        output.append({"image": name, "n_draws": len(values),
                       "mean_delta_psnr_db": statistics.mean(values),
                       "sd_delta_psnr_db": statistics.stdev(values),
                       "min_delta_psnr_db": min(values), "max_delta_psnr_db": max(values),
                       "tv_psnr_wins": sum(x > 0 for x in values)})
    return output


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    (output / "arrays").mkdir()
    settings = ADMM()
    write_json(output / "solver_checks.json", run_checks())
    print("Independent solver checks passed", flush=True)
    model = PeriodicBlur(cfg.SHAPE, cfg.BLUR_SIZE, cfg.BLUR_STD)
    tuning, selected = tune(model, settings)
    write_rows(output / "validation.csv", tuning)
    freeze = {
        "kernel": {"shape": [cfg.BLUR_SIZE]*2, "sigma_px": cfg.BLUR_STD, "boundary": "periodic"},
        "preprocessing": {"shape": cfg.SHAPE, "data_range": 1, "gray_weights": [0.2125, 0.7154, 0.0721],
                          "resize": "bilinear with antialiasing and reflection"},
        "admm": asdict(settings),
        "weights": [{"method": m, "sigma": s, "lambda": l} for (m, s), l in selected.items()],
        "validation_seeds": cfg.VALIDATION,
        "test_seeds": cfg.BASELINE | cfg.ADDITIONAL_SEEDS,
        "noise_order": cfg.NOISE,
        "repeat_seed_formula": "20270101 + 100*repeat + 10*image_index + 1, zero-based",
        "metrics": {"clip_only_for_scoring": [0, 1], "ssim_window": 7},
        "versions": {"python": platform.python_version(), **{
            pkg: version(pkg) for pkg in ("numpy", "scipy", "scikit-image", "matplotlib")}},
    }
    write_json(output / "frozen_settings.json", freeze)

    scored = []
    regions = []
    repeats = []
    for name, seeds in (cfg.BASELINE | cfg.ADDITIONAL_SEEDS).items():
        truth = reference(name)
        blurred = model.forward(truth)
        for sigma, seed in zip(cfg.NOISE, seeds, strict=True):
            obs = observe(blurred, sigma, seed)
            featured = name in cfg.BASELINE and sigma == cfg.REPEAT_SIGMA
            row, t, v, history = evaluate_case(model, name, truth, obs, sigma, seed,
                                               selected, settings, trace=featured)
            row["split"] = "original" if name in cfg.BASELINE else "additional"
            scored.append(row)
            if sigma == cfg.REPEAT_SIGMA:
                regions.extend({"image": name, "sigma": sigma, **r}
                               for r in region_errors(truth, t, v))
            if featured:
                np.savez_compressed(output / "arrays" / f"{name}_high.npz",
                                    reference=truth, observed=obs, tikhonov=t, tv=v)
                write_json(output / f"{name}_admm.json", history)
        print(f"Completed both main noise levels for {name}", flush=True)
        if name in cfg.BASELINE:
            i = list(cfg.BASELINE).index(name)
            for repeat in range(cfg.REPEATS):
                seed = cfg.REPEAT_BASE + 100*repeat + 10*i + 1
                obs = observe(blurred, cfg.REPEAT_SIGMA, seed)
                row, _, _, _ = evaluate_case(model, name, truth, obs, cfg.REPEAT_SIGMA,
                                             seed, selected, settings)
                repeats.append({"repeat": repeat, **row})
            print(f"Completed all {cfg.REPEATS} paired high-noise draws for {name}", flush=True)

    write_rows(output / "held_out.csv", scored)
    write_rows(output / "regions.csv", regions)
    write_rows(output / "noise_repeats.csv", repeats)
    write_json(output / "summary.json", {
        "counts": {"validation_reconstructions": len(tuning),
                   "test_reconstructions": 2*len(scored),
                   "repeat_reconstructions": 2*len(repeats)},
        "held_out": paired_summary(scored),
        "noise_repeats": repeat_summary(repeats),
        "original_regions_50_percent": [r for r in regions if r["fraction"] == .5
                                         and r["image"] in cfg.BASELINE],
    })
    from .figures import build_figures
    build_figures(output)
    print(f"Results written to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory to preserve the existing run")
    run(args.output)


if __name__ == "__main__":
    main()
