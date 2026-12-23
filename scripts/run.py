"""Launch one natural-image task in the active method environment."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "methods"
DDIFF = json.loads((CONFIG / "ddiff/tasks.json").read_text())
DAPS = json.loads((CONFIG / "daps/commands.json").read_text())
BLIND = ["motion_deblur", "gaussian_deblur", "turbulence"]


def selection(method, dataset, task):
    if method == "blinddps":
        if dataset != "ffhq" or task not in BLIND:
            raise ValueError("Use ffhq with " + ", ".join(BLIND))
        return None
    for row in DDIFF:
        if row["dataset"] == dataset and row["task_key"] == task:
            return row
    raise ValueError("Choose one of " + ", ".join(sorted({x["task_key"] for x in DDIFF})))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("method", choices=["ddiff", "daps", "blinddps"])
    cli.add_argument("dataset", choices=["ffhq", "imagenet"])
    cli.add_argument("task")
    cli.add_argument("--limit", type=int, choices=range(1, 101), default=100, metavar="1..100")
    cli.add_argument("--dry-run", action="store_true")
    args = cli.parse_args()
    method, ds, task = args.method, args.dataset, args.task
    try:
        row = selection(method, ds, task)
    except ValueError as exc:
        cli.error(str(exc))
    src = ROOT / "vendor" / method
    out = ROOT / "runs" / method / ds / task
    if not args.dry_run:
        if not src.is_dir():
            cli.error(f"Run python scripts/setup.py {method} first.")
        if out.exists():
            cli.error(f"Move the previous output first to avoid mixing runs: {out}")

    def launch(*cmd, cpu=False):
        cmd = [sys.executable, *map(str, cmd)]
        print(cmd, flush=True)
        if not args.dry_run:
            env = dict(os.environ)
            if cpu:
                env["CUDA_VISIBLE_DEVICES"] = ""
            subprocess.run(cmd, cwd=src, env=env, check=True)

    if method == "daps":
        options = DAPS[ds + "/" + task]
        launch("posterior_sample.py", *options, f"data.end_id={args.limit}", f"save_dir={out}")
    elif method == "blinddps":
        if args.limit != 100:
            cli.error("BlindDPS reads all images in data/samples. Choose the subset there.")
        turbulence = task == "turbulence"
        extra = ["--tilt_model_config=configs/tilt_model_config.yaml"] if turbulence else []
        launch("turbulence_demo.py" if turbulence else "blind_deblur_demo.py",
               "--img_model_config=configs/model_config.yaml",
               "--kernel_model_config=configs/kernel_model_config.yaml",
               "--diffusion_config=configs/diffusion_config.yaml",
               f"--task_config=configs/{task}_config.yaml", "--reg_ord=1", "--reg_scale=1.0",
               f"--save_dir={out}", *extra)
        launch(CONFIG / "blinddps/evaluate.py", out / ("turbulence" if turbulence else "blind_blur"))
    else:
        # One input directory per invocation reproduces the original batch-of-one jobs.
        folder = src / "datasets" / ("test-" + ds)
        for i in range(49000, 49000 + args.limit):
            fname = f"{i}.png" if ds == "ffhq" else f"ILSVRC2012_val_{i:08}.JPEG"
            retry = ds == "imagenet" and task == "hdr" and i in (49006, 49091)
            options = [arg for k in ("task", "method", "scale", "forward_step", "mask_type",
                                     "num_runs") for arg in ("--" + k, row[k])]
            with tempfile.TemporaryDirectory() as tmp:
                if not args.dry_run:
                    shutil.copyfile(folder / fname, Path(tmp) / fname)
                launch("ddiff_hdr.py" if retry else "ddiff_sample.py", "--dataset", ds,
                       "--testdata_path", tmp, "--output_path", out / fname,
                       "--batch_size", 1, *options, cpu=retry)


if __name__ == "__main__":
    main()
