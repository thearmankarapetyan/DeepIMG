"""Reconstruct every simulated ultrasound image with the CAMUS fine-tune.

Uses the same PSF, the same 40-step DAPS schedule, and the same separate
image calls as the earlier ultrasound run. Results go to a new folder, so
the FFHQ reconstructions are left in place. In-vivo images are not run.
"""

import os
import sys
from pathlib import Path

US_ROOT = Path(__file__).resolve().parents[1] / "ultrasound"
DAPS_ROOT = Path(__file__).resolve().parents[2] / "vendor/daps"
sys.path.insert(0, str(US_ROOT))
sys.path.insert(0, str(DAPS_ROOT))

import run_all as ra

device = os.environ.get("DAPS_DEVICE", "cuda:0")
if device == "cuda":
    device = "cuda:0"
os.environ["DAPS_DEVICE"] = device

CHECKPOINT = Path(os.environ["DAPS_MODEL"])
if not CHECKPOINT.is_file():
    raise SystemExit("missing fine-tuned checkpoint " + str(CHECKPOINT))

ra.OUT = Path(os.environ.get(
    "DAPS_SIMU_OUT",
    str(Path(__file__).resolve().parents[2] / "runs/finetune/results" / CHECKPOINT.stem),
))
ra.OUT.mkdir(parents=True, exist_ok=True)


def lock_channels(model):
    denoiser = model.tweedie

    def tweedie(x, sigma):
        restored = denoiser(x, sigma)
        return restored.mean(dim=1, keepdim=True).repeat(1, restored.shape[1], 1, 1)

    model.tweedie = tweedie
    return model


def use_finetune(get_model):
    def wrapped(*args, **kwargs):
        config = kwargs.get("model_config")
        if isinstance(config, dict):
            config["model_path"] = str(CHECKPOINT)
            print("checkpoint", CHECKPOINT, "channels locked to their mean", flush=True)
        return lock_channels(get_model(*args, **kwargs))
    return wrapped


ra.get_model = use_finetune(ra.get_model)

build_cases = ra.build_cases


def simu_cases():
    cases = [case for case in build_cases() if case["group"] == "simu"]
    print("simu images", len(cases), flush=True)
    return cases


ra.build_cases = simu_cases
print("output", ra.OUT, flush=True)
ra.main()
