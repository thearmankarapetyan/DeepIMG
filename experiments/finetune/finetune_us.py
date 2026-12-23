"""Longer ultrasound fine-tune of the FFHQ denoiser.

Batches mix three sources. CAMUS echocardiography uses the official training
patients. BUSI is breast ultrasound, FETAL_PLANES_DB is maternal-fetal
ultrasound. Synthetic speckle is still
included. The course simu files are not read. The loss supervises the
average of the three color channels.

Cite the clinical sets when these weights are used:
S. Leclerc et al., IEEE TMI, 2019.
W. Al-Dhabyani et al., Data in Brief, 2020.
X. P. Burgos-Artizzu et al., Scientific Reports, 2020.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finetune_camus as camus
from medical_data import dataset_splits
from forward_operator import Operator
from sampler import get_sampler
from speckle import speckle_field, speckle_image

DAPS_ROOT = camus.DAPS_ROOT


def gray(prediction):
    return prediction.mean(dim=1, keepdim=True).repeat(1, prediction.shape[1], 1, 1)


def to_channels(image):
    tensor = torch.from_numpy(np.ascontiguousarray(image))[None].repeat(3, 1, 1)
    return tensor * 2 - 1


def image_tensor(path):
    with Image.open(path) as picture:
        gray_image = np.asarray(picture.convert("L"), dtype=np.float32)
    gray_image = np.nan_to_num(gray_image)
    low, high = np.percentile(gray_image, [1, 99])
    if high <= low:
        high = low + 1.0
    gray_image = np.clip((gray_image - low) / (high - low), 0, 1)
    tensor = torch.from_numpy(gray_image)[None, None]
    tensor = F.interpolate(tensor, size=(256, 256), mode="bilinear", align_corners=False)
    return tensor.repeat(1, 3, 1, 1)[0] * 2 - 1


class ImageFiles(Dataset):
    def __init__(self, paths):
        self.paths = [str(path) for path in paths]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        return image_tensor(self.paths[index])


class MixedFrames(Dataset):
    def __init__(self, camus_items, medical_paths, synth_count, seed0):
        self.camus = camus.CamusFrames(camus_items)
        self.medical = ImageFiles(medical_paths)
        self.synth_count = int(synth_count)
        self.seed0 = int(seed0)

    def __len__(self):
        return len(self.camus) + len(self.medical) + self.synth_count

    def __getitem__(self, index):
        if index < len(self.camus):
            return self.camus[index]
        index -= len(self.camus)
        if index < len(self.medical):
            return self.medical[index]
        return to_channels(speckle_image(self.seed0 + index))


def daps_sigmas(num_steps=40, sigma_max=100.0, sigma_min=0.1, rho=7.0):
    """The 40 noise levels of the ultrasound DAPS annealing schedule."""
    ramp = np.linspace(0.0, 1.0, num_steps)
    sigmas = (sigma_max ** (1.0 / rho) + ramp * (sigma_min ** (1.0 / rho) - sigma_max ** (1.0 / rho))) ** rho
    return torch.tensor(sigmas, dtype=torch.float32)


SCHEDULE = daps_sigmas()


def denoising_loss(model, clean):
    choice = torch.randint(0, SCHEDULE.shape[0], (clean.shape[0],))
    sigma = SCHEDULE[choice].to(clean.device)
    noisy = clean + torch.randn_like(clean) * sigma.view(-1, 1, 1, 1)
    prediction = model.tweedie(noisy, sigma)
    error = (prediction - clean).pow(2).flatten(1).mean(dim=1)
    return error.mean()


def denoising_score(model, groups, noise):
    """Equal-weight error at every DAPS noise level, per image group."""
    scores = {}
    for name, clean in groups.items():
        total = 0.0
        for sigma_value in SCHEDULE.tolist():
            sigma = torch.full((clean.shape[0],), sigma_value, device=clean.device)
            noisy = clean + noise[:clean.shape[0]] * sigma.view(-1, 1, 1, 1)
            prediction = model.tweedie(noisy, sigma)
            total += float((prediction - clean).pow(2).mean())
        scores[name] = total / float(SCHEDULE.shape[0])
    total_images = sum(clean.shape[0] for clean in groups.values())
    scores["all"] = sum(scores[name] * groups[name].shape[0] for name in groups) / float(total_images)
    return scores


class PSFBlur(Operator):
    def __init__(self, kernel, sigma=0.05):
        super().__init__(sigma=sigma)
        kernel = np.asarray(kernel, dtype=np.float32)
        kernel = np.clip(np.nan_to_num(kernel), 0, None)
        kernel = kernel / kernel.sum()
        self.weight = torch.tensor(kernel).view(1, 1, *kernel.shape).repeat(3, 1, 1, 1)

    def __call__(self, x):
        weight = self.weight.to(device=x.device, dtype=x.dtype)
        pad_h = weight.shape[-2] // 2
        pad_w = weight.shape[-1] // 2
        return F.conv2d(F.pad(x, (pad_w, pad_w, pad_h, pad_h), mode="reflect"), weight, groups=3)


def psnr_value(reconstruction, reference):
    restored = (reconstruction.clamp(-1, 1) * 0.5 + 0.5).flatten()
    truth = (reference.clamp(-1, 1) * 0.5 + 0.5).flatten()
    mse = torch.mean((restored - truth) ** 2).clamp(min=1e-12)
    return float(10.0 * torch.log10(1.0 / mse))


def phantom_cases(seeds):
    cases = []
    for seed in seeds:
        image, kernel = speckle_field(seed)
        clean = to_channels(image)[None]
        cases.append((clean, kernel))
    return cases


def phantom_psnr(model, sampler, cases, device):
    model.eval()
    scores = []
    for index, (clean, kernel) in enumerate(cases):
        clean = clean.to(device)
        operator = PSFBlur(kernel)
        torch.manual_seed(1000 + index)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(1000 + index)
        with torch.no_grad():
            observation = operator.measure(clean).clamp(-1, 1)
        reconstruction = sampler.sample(
            model, sampler.get_start(1, model), operator, observation,
            verbose=False, record=False, gt=clean,
        )
        scores.append(psnr_value(reconstruction, clean))
    model.train()
    return float(np.mean(scores)), scores


def load_model(device):
    model = camus.get_model(name="ddpm", device=device, requires_grad=True, model_config={
        "image_size": 256,
        "num_channels": 128,
        "num_res_blocks": 1,
        "channel_mult": "",
        "learn_sigma": True,
        "class_cond": False,
        "use_checkpoint": True,
        "attention_resolutions": 16,
        "num_heads": 4,
        "num_head_channels": 64,
        "num_heads_upsample": -1,
        "use_scale_shift_norm": True,
        "dropout": 0.0,
        "resblock_updown": True,
        "use_fp16": False,
        "use_new_attention_order": False,
        "model_path": str(DAPS_ROOT / "checkpoints" / "ffhq256.pt"),
    })
    model.train()
    return model


def save_preview(model, batch, path, noise):
    model.eval()
    with torch.no_grad():
        sigma = torch.full((batch.shape[0],), 1.0, device=batch.device)
        restored = gray(model.tweedie(batch + noise, sigma)).clamp(-1, 1)
    model.train()
    panel = torch.cat([batch, (batch + noise).clamp(-1, 1), restored], dim=0)
    from torchvision.utils import save_image
    save_image(panel * 0.5 + 0.5, path, nrow=batch.shape[0])


def state_copy(model):
    return {key: value.detach().cpu().clone() for key, value in model.model.model.state_dict().items()}


def named_split(medical, token):
    for name, value in medical.items():
        if token in name.lower():
            return name, value
    raise RuntimeError("missing medical split " + token)


def lock_channels(model):
    raw = model.tweedie

    def tweedie(x, sigma):
        out = raw(x, sigma)
        return out.mean(dim=1, keepdim=True).repeat(1, out.shape[1], 1, 1)

    model.tweedie = tweedie
    return model


def main():
    root = Path(os.environ.get("CAMUS_ROOT", str(Path(__file__).resolve().parents[2] / "runs/finetune")))
    database = camus.find_database(root / "data")
    items = camus.index_sequences(database)
    train_items, val_items = camus.split_items(items, database)
    medical = dataset_splits(root / "data" / "medical")
    if not medical:
        raise RuntimeError("No extra medical images under " + str(root / "data" / "medical"))
    medical_train = []
    medical_counts = {}
    for name, (train_paths, val_paths, rule) in medical.items():
        medical_train.extend(train_paths)
        medical_counts[name] = {"train": len(train_paths), "val": len(val_paths), "rule": rule}
        print("medical", name, "train", len(train_paths), "val", len(val_paths), rule, flush=True)
    _fetal_name, (fetal_train, fetal_val, _fetal_rule) = named_split(medical, "fetal")
    _busi_name, (busi_train, busi_val, _busi_rule) = named_split(medical, "busi")
    del fetal_train, busi_train
    synth_count = len(train_items) + len(medical_train)
    print(
        "frames camus train", len(train_items),
        "camus val", len(val_items),
        "other medical train", len(medical_train),
        "synth per epoch", synth_count,
        "phantom share", round(synth_count / float(len(train_items) + len(medical_train) + synth_count), 3),
        flush=True,
    )

    device = "cuda"
    torch.manual_seed(42)
    model = lock_channels(load_model(device))
    learning_rate = float(os.environ.get("CAMUS_LR", "1e-4"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.0)
    train_loader = DataLoader(
        MixedFrames(train_items, medical_train, synth_count, seed0=100000),
        batch_size=4, shuffle=True, num_workers=0,
        drop_last=True, pin_memory=False,
    )

    camus_set = camus.CamusFrames(val_items)
    groups = {
        "camus": torch.stack([camus_set[index] for index in range(8)]).to(device),
        "fetal": torch.stack([image_tensor(path) for path in fetal_val[:4]]).to(device),
        "busi": torch.stack([image_tensor(path) for path in busi_val[:1]]).to(device),
        "phantom": torch.stack([to_channels(speckle_image(index)) for index in range(8)]).to(device),
    }
    generator = torch.Generator(device="cpu")
    generator.manual_seed(123)
    val_noise = torch.randn(8, 3, 256, 256, generator=generator).to(device)
    print(
        "val images",
        {name: tensor.shape[0] for name, tensor in groups.items()},
        "stop on this ultrasound val",
        "sigmas", int(SCHEDULE.shape[0]),
        "unweighted",
        flush=True,
    )

    preview_clean = torch.stack([
        camus_set[0], camus_set[1],
        image_tensor(fetal_val[0]), image_tensor(busi_val[0]),
        to_channels(speckle_image(2000)), to_channels(speckle_image(2001)),
    ]).to(device)
    preview_noise = torch.randn_like(preview_clean)

    out = root / "checkpoints"
    out.mkdir(parents=True, exist_ok=True)
    best_path = out / "ffhq256_us_v4.pt"
    last_path = out / "ffhq256_us_v4_last.pt"
    save_preview(model, preview_clean, out / "preview_us_v4_before.png", preview_noise)

    model.eval()
    with torch.no_grad():
        start_scores = denoising_score(model, groups, val_noise)
    start_denoise = start_scores["all"]
    print("ultrasound val at start", {key: round(value, 5) for key, value in start_scores.items()}, flush=True)

    steps = int(os.environ.get("CAMUS_STEPS", "20000"))
    check_every = int(os.environ.get("CAMUS_CHECK_EVERY", "500"))
    patience = int(os.environ.get("CAMUS_PATIENCE", "5"))
    step = 0
    losses = []
    best_denoise = start_denoise
    best_step = 0
    wait = 0
    nan_steps = 0
    history = [{"step": 0, "denoise": start_scores, "lr": learning_rate}]
    torch.save(state_copy(model), best_path)
    print("ultrasound val reference", round(start_denoise, 5), "lr", learning_rate, flush=True)

    stop_reason = "max steps"
    while step < steps:
        for batch in train_loader:
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            batch = batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = denoising_loss(model, batch)
            if not torch.isfinite(loss):
                nan_steps += 1
                print("nonfinite loss", nan_steps, flush=True)
                if nan_steps >= 5:
                    raise RuntimeError("training loss became non-finite")
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            losses.append(float(loss.detach()))
            if step == 1 or step % 100 == 0:
                recent = sum(losses[-100:]) / len(losses[-100:])
                print("step", step, "loss", round(recent, 5), "lr", round(optimizer.param_groups[0]["lr"], 7), flush=True)
            if step % check_every == 0 or step >= steps:
                model.eval()
                with torch.no_grad():
                    scores = denoising_score(model, groups, val_noise)
                model.train()
                print(
                    "step", step,
                    "ultrasound_val", round(scores["all"], 5),
                    "camus", round(scores["camus"], 5),
                    "fetal", round(scores["fetal"], 5),
                    "busi", round(scores["busi"], 5),
                    "phantom", round(scores["phantom"], 5),
                    "best", round(best_denoise, 5),
                    "wait", wait,
                    "lr", learning_rate,
                    flush=True,
                )
                history.append({"step": step, "denoise": scores, "lr": learning_rate})
                if scores["all"] < best_denoise:
                    best_denoise = scores["all"]
                    best_step = step
                    wait = 0
                    torch.save(state_copy(model), best_path)
                    print("saved best ultrasound val", step, round(best_denoise, 5), flush=True)
                else:
                    wait += 1
                    print("no ultrasound val gain", wait, "of", patience, flush=True)
                    if wait >= patience:
                        stop_reason = "early stopping patience %d on ultrasound val" % patience
                        break
            if step % 2000 == 0:
                save_preview(model, preview_clean, out / ("preview_us_v4_%d.png" % step), preview_noise)
                torch.save(state_copy(model), last_path)
            if step >= steps:
                break
        if stop_reason != "max steps" or step >= steps:
            break

    torch.save(state_copy(model), last_path)
    save_preview(model, preview_clean, out / "preview_us_v4_after.png", preview_noise)
    (out / "train_us_v4_log.json").write_text(json.dumps({
        "steps": step,
        "stop": stop_reason,
        "camus_train_frames": len(train_items),
        "camus_val_frames": len(val_items),
        "medical": medical_counts,
        "synthetic_per_epoch": synth_count,
        "val_images": {name: int(tensor.shape[0]) for name, tensor in groups.items()},
        "loss": "unweighted MSE at the 40 EDM rho=7 sigmas from 100 to 0.1",
        "lr": learning_rate,
        "start_ultrasound_val": start_denoise,
        "best_ultrasound_val": best_denoise,
        "best_step": best_step,
        "patience": patience,
        "check_every": check_every,
        "final_loss": losses[-1] if losses else None,
        "mean_loss_last_100": (sum(losses[-100:]) / len(losses[-100:])) if losses else None,
        "checkpoint": str(best_path),
        "history": history,
        "channels": "tweedie output is the mean of the three channels, repeated",
        "source": "CAMUS train patients, BUSI, FETAL_PLANES_DB, and synthetic speckle. Course simu images were not used. Early stopping uses the ultrasound validation error.",
    }, indent=2) + "\n")
    print("wrote", best_path, "best_step", best_step, "best_ultrasound_val", best_denoise, "stop", stop_reason, flush=True)


if __name__ == "__main__":
    main()
