"""Run the existing DDiff sampler with either the paper or ultrasound operator."""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "runs/ultrasound/ddiff"
SOURCE = REPO / "vendor/ddiff"


def write_metrics(folder, record):
    temporary = folder / "metrics.partial"
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(folder / "metrics.json")
    print(json.dumps(record), flush=True)


def run_paper(index):
    all_cases = json.loads((REPO / "methods/ddiff/tasks.json").read_text())
    tasks = {case["task_key"]: case for case in all_cases if case["dataset"] == "ffhq"}
    task = tasks[sorted(tasks)[index]]
    folder = ROOT / "results/paper_protocol" / task["task_key"]
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "metrics.json").exists():
        return
    images = sorted((ROOT / "references").glob("*.png"))
    command = [
        sys.executable, "-u", "ddiff_sample.py", "--dataset", "ffhq",
        "--testdata_path", str(ROOT / "references"), "--output_path", str(folder),
        "--batch_size", str(len(images)), "--gpu", "0",
    ]
    for key in ("task", "method", "mask_type", "scale", "forward_step", "num_runs"):
        command.extend(["--" + key, str(task[key])])
    subprocess.run(command, cwd=SOURCE, check=True)
    with (folder / "image_quality_metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    rows = [row for row in rows if row.get("Image") in {p.name for p in images}]
    if len(rows) != len(images):
        raise RuntimeError(f"Incomplete metrics for {folder}")
    for row in rows:
        if not np.isfinite([float(row[key]) for key in ("PSNR", "SSIM", "LPIPS")]).all():
            raise RuntimeError(f"Non-finite metrics for {row['Image']}")
    write_metrics(folder, {"task": task["task_key"], "images": len(rows), "command": command})


def run_ultrasound(index):
    import torch
    import torch.nn.functional as F
    from torchvision.utils import save_image

    case = json.loads((ROOT / "cases.json").read_text())[index]
    folder = ROOT / "results/ultrasound_psf" / case["name"]
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "metrics.json").exists():
        return
    filename = SOURCE / "ddiff_sample.py"
    boundary = "################ evaluation over the test set ####################"
    implementation, separator, _ = filename.read_text().partition(boundary)
    if not separator:
        raise RuntimeError("DDiff evaluation boundary was not found")
    os.chdir(SOURCE)
    sys.path.insert(0, str(SOURCE))
    sys.argv = [str(filename), "--dataset", "ffhq", "--gpu", "0"]
    ddiff = {"__name__": "__main__", "__file__": str(filename)}
    exec(compile(implementation, str(filename), "exec"), ddiff)
    device = ddiff["device"]
    if device.type != "cuda":
        raise RuntimeError("CUDA was not allocated")
    data = np.load(ROOT / "cases" / case["name"] / "input.npz")
    kernel = np.clip(np.nan_to_num(data["kernel"]), 0, None)
    if kernel.sum() <= 0:
        raise ValueError("Empty ultrasound PSF")
    kernel = np.pad(kernel, [(0, int(size % 2 == 0)) for size in kernel.shape])
    kernel /= kernel.sum()
    weight = torch.as_tensor(kernel, dtype=torch.float32, device=device)[None, None].repeat(3, 1, 1, 1)
    pad_h, pad_w = (size // 2 for size in kernel.shape)

    def blur(image):
        padded = F.pad(image, (pad_w, pad_w, pad_h, pad_h), mode="reflect")
        return F.conv2d(padded, weight, groups=3)

    torch.manual_seed(42)
    reference = torch.from_numpy(data["reference"]).to(device) if "reference" in data else None
    if case["synthetic_measurement"]:
        observation = ddiff["noiser"](blur(reference)).clamp(-1, 1)
    else:
        observation = torch.from_numpy(data["observation"]).to(device)
    sample = ddiff["p_sample_loop"](
        model=ddiff["model"], x_start=torch.randn_like(observation).requires_grad_(),
        measurement=observation, measurement_cond_fn=ddiff["conditioning"],
        task="deconv", method="admm_ddim", mask=blur, scale=2.9, forward_step=50,
        record=False, save_root=str(folder),
    )
    if not torch.isfinite(sample).all():
        raise RuntimeError(f"DDiff returned non-finite values for {case['name']}")
    for name, tensor in (("measurement", observation), ("reconstruction", sample), ("reference", reference)):
        if tensor is not None:
            save_image((tensor.detach().cpu() + 1) / 2, folder / (name + ".png"))
    np.save(folder / "psf.npy", kernel)
    ddiff["plt"].imsave(folder / "psf.png", kernel, cmap="gray")

    if reference is not None:
        loss = ddiff["lpips"].LPIPS(net="alex").to(device).eval()
        target = reference[0].permute(1, 2, 0).cpu().numpy()
        data_range = float(np.ptp(target))
        for key, predicted in (("measurement", observation), ("reconstruction", sample)):
            pixels = predicted[0].detach().permute(1, 2, 0).cpu().numpy()
            with torch.no_grad():
                perceptual = float(loss(reference, predicted).item())
            case[key] = {
                "PSNR": float(ddiff["psnr"](target, pixels, data_range=data_range)),
                "SSIM": float(ddiff["ssim"](target, pixels, channel_axis=2, data_range=data_range, win_size=5)),
                "LPIPS": perceptual,
                "MSE": float(np.mean(((pixels - target) / 2) ** 2)),
            }
    else:
        for key, tensor in (("measurement", observation), ("reconstruction", sample)):
            plane = ((tensor[0, 0].detach().cpu().numpy() + 1) / 2).clip(0, 1)
            center = plane[85:170, 85:170]
            border = np.concatenate((plane[:32].ravel(), plane[-32:].ravel(),
                                     plane[:, :32].ravel(), plane[:, -32:].ravel()))
            ratio = abs(center.mean() - border.mean()) / np.sqrt(center.var() + border.var() + 1e-8)
            case[key] = {"center_border_CNR_dB": float(20 * np.log10(ratio + 1e-8))}
    write_metrics(folder, case)


if __name__ == "__main__":
    index = int(sys.argv[1])
    if not 0 <= index < 29:
        raise SystemExit("Choose an index from 0 to 28")
    if index < 21:
        run_ultrasound(index)
    else:
        run_paper(index - 21)
