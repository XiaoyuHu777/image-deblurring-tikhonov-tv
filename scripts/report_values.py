"""Render the report's quantitative macros from the saved JSON summary."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT / "results/summary.json").read_text())
moon = next(r for r in data["original_regions_50_percent"]
            if r["image"] == "moon" and r["region"] == "lowest_gradient")
values = {"MoonShare": f"{100*moon['share_of_drop']:.1f}" + r"\%",
          "MoonFlatDrop": f"{moon['sse_drop']:.2f}",
          "MoonTotalDrop": f"{moon['whole_image_drop']:.2f}"}
for row in data["held_out"]:
    key = {"original_three": "Original", "additional_twelve": "New",
           "all_fifteen": "All"}[row["group"]] + ("Low" if row["sigma"] == .01 else "High")
    values[key + "Mean"] = f"{row['mean_delta_psnr_db']:+.2f}"
    values[key + "Median"] = f"{row['median_delta_psnr_db']:+.2f}"
    values[key + "Wins"] = f"{row['tv_psnr_wins']}/{row['n_images']}"
    values[key + "SSIMWins"] = f"{row['tv_ssim_wins']}/{row['n_images']}"
for row in data["noise_repeats"]:
    key = row["image"].capitalize()
    values[key + "RepeatMean"] = f"{row['mean_delta_psnr_db']:+.3f}"
    values[key + "RepeatSD"] = f"{row['sd_delta_psnr_db']:.3f}"
dest = ROOT / "report/numbers.tex"
dest.write_text("% Generated from results/summary.json by scripts/report_values.py\n" + "\n".join(
    "\\newcommand{\\" + name + "}{" + value + "}" for name, value in values.items()
) + "\n")
