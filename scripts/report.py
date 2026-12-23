"""Recompute the paper comparisons using only Python's standard library."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import textwrap
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TASKS = {
    "downsample": "Super-resolution ×4", "inpaint_box": "Box inpainting",
    "inpaint_random": "Random inpainting", "deconv": "Gaussian deblurring",
    "motion_deblur": "Motion deblurring", "phase_retrieval": "Phase retrieval",
    "nonlinear_blur": "Nonlinear deblurring", "hdr": "HDR",
}
METRICS = ["psnr", "ssim", "lpips"]


def read(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def averages(rows, fields):
    return [mean(float(row[k]) for row in rows) for k in fields]


def natural():
    cases = defaultdict(list)
    for row in read("natural.csv"):
        cases[row["method"], row["dataset"], row["task"], row["image"]].append(row)
    groups = defaultdict(list)
    for (*key, image), runs in cases.items():
        expected = 4 if key[0] == "DAPS" and key[2] == "phase_retrieval" else 1
        if sorted(int(row["run"]) for row in runs) != list(range(1, expected + 1)):
            raise ValueError(f"Invalid runs for {key} {image}")
        # DAPS display() selects each metric's optimum independently.
        groups[tuple(key)].append({
            k: (min if k == "lpips" else max)(float(row[k]) for row in runs)
            for k in METRICS
        })
    results = {}
    for ref in read("published.csv"):
        key = ref["method"], ref["dataset"], ref["task"]
        if len(groups[key]) != 100 or key in results:
            raise ValueError(f"Expected one reference and 100 images for {key}")
        results[key] = (averages([ref], METRICS), averages(groups[key], METRICS))
    if len(results) != 32 or results.keys() != groups.keys():
        raise ValueError("Incomplete comparison")
    return results


def paired():
    out = {}
    data = read("ultrasound.csv")
    for method in ["DDiff", "DAPS"]:
        for mode in ["bmode", "rf"]:
            rows = [x for x in data if x["subset"] == "paired" and x["method"] == method
                    and x["representation"] == mode]
            if sorted(x["case"] for x in rows) != ["1", "2", "3"]:
                raise ValueError("Expected three distinct simulations")
            out[method, mode] = averages(rows, ["obs_psnr", "recon_psnr", "obs_ssim", "recon_ssim"])
    return out


def markdown():
    lines = ["# Experiment tables", "",
             "Each cell shows **paper → DeepIMG**. Higher PSNR (dB) and SSIM are better. "
             "Lower LPIPS is better. Each team mean uses 100 images. "
             "[Read the evaluation protocol](../docs/methods.md) before comparing methods.", ""]
    for (method, dataset, task), (ref, actual) in natural().items():
        if task == "downsample" and method == "DDiff":
            lines += ["## " + ("FFHQ" if dataset == "ffhq" else "ImageNet"), "",
                      "| Task | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ |",
                      "| --- | --- | ---: | ---: | ---: |"]
        cells = [f"{a:.{n}f} → {b:.{n}f}" for a,b,n in zip(ref, actual, [2,3,3])]
        lines.append(f"| {TASKS[task]} | {method} | " + " | ".join(cells) + " |")
        if task == "hdr" and method == "DAPS":
            lines.append("")
    lines += ["## BlindDPS on FFHQ", "", "Paper and team sample counts differ. "
              "The team values come from slide 46 of the 26 November presentation.", "",
              "| Blur | Source | Images | FID ↓ | LPIPS ↓ | PSNR ↑ |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for x in read("blinddps.csv"):
        lines.append("| {task} | {source} | {n} | {fid} | {lpips} | {psnr} |".format(
            **{**x, "task": x["task"].split("_")[0].capitalize(),
               "source": "Paper" if x["source"] == "paper" else "Team slides"}
        ))
    lines += ["", "## Simulated ultrasound", "", "Measurement → reconstruction, cases 1–3. "
              "The two evaluation pipelines use different intensity ranges.", "",
              "| Method | Signal | PSNR ↑ | SSIM ↑ |", "| --- | --- | ---: | ---: |"]
    for (method, mode), (p, q, s, t) in paired().items():
        lines.append(f"| {method} | {'B-mode' if mode == 'bmode' else 'RF'} | {p:.2f} → {q:.2f} | {s:.3f} → {t:.3f} |")
    lines += ["", "## DAPS fine-tuning", "", "Mean reconstruction PSNR in dB on cases 1–3. "
              "Variants use channel averaging and adapted weights. See [training notes](../docs/ultrasound.md).",
              "", "| Run | B-mode | RF |", "| --- | ---: | ---: |"]
    variants = read("finetuning.csv")
    for name in sorted({r["variant"] for r in variants}):
        values = [mean(float(x["recon_psnr"]) for x in variants if x["variant"] == name and
                       x["case"] in ("1", "2", "3") and x["representation"] == m)
                  for m in ("bmode", "rf")]
        lines.append(f"| `{name}` | {values[0]:.2f} | {values[1]:.2f} |")
    lines += ["", "## Attention pilot", "", "Eight FFHQ inputs per setting, one draw per input.",
              "", "| Setting | PSNR ↑ | SSIM ↑ | LPIPS ↓ |", "| --- | ---: | ---: | ---: |"]
    att = read("attention.csv")
    for name in sorted({r["experiment"] for r in att}):
        p,s,l = averages([x for x in att if x["experiment"] == name], METRICS)
        lines.append(f"| `{name}` | {p:.2f} | {s:.3f} | {l:.3f} |")
    lines = [line if line.startswith("|") else textwrap.fill(
        line, width=80, break_long_words=False, break_on_hyphens=False
    ) for line in lines]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="update results/README.md")
    if parser.parse_args().write:
        (RESULTS / "README.md").write_bytes(markdown().encode("utf-8"))
    else:
        print(markdown())
