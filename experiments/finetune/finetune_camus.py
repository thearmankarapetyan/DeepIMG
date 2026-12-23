import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

DAPS_ROOT = Path(os.environ.get("DAPS_ROOT", str(Path(__file__).resolve().parents[2] / "vendor/daps")))
sys.path.insert(0, str(DAPS_ROOT))

from model import get_model


def find_database(root):
    matches = sorted(root.rglob("patient0001"))
    if not matches:
        raise FileNotFoundError("No CAMUS patient0001 directory under " + str(root))
    return matches[0].parent


def patient_number(path):
    for part in Path(path).parts:
        if part.startswith("patient") and part[7:].isdigit():
            return int(part[7:])
    raise ValueError("No patient id in " + str(path))


def load_split(database):
    groups = {}
    for name in ("subgroup_training.txt", "subgroup_validation.txt", "subgroup_testing.txt"):
        for path in database.rglob(name):
            ids = []
            for line in path.read_text().splitlines():
                token = line.strip().split()[0] if line.strip() else ""
                if token.startswith("patient"):
                    ids.append(int(token[7:]))
                elif token.isdigit():
                    ids.append(int(token))
            groups[name] = set(ids)
    if "subgroup_training.txt" in groups:
        train_ids = groups["subgroup_training.txt"]
        holdout = groups.get("subgroup_validation.txt", set()) | groups.get("subgroup_testing.txt", set())
        return train_ids, holdout
    return None, None


class CamusFrames(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, frame = self.items[index]
        volume = np.asanyarray(nib.load(str(path)).dataobj)
        image = np.asarray(volume if volume.ndim == 2 else np.take(volume, frame, axis=-1), dtype=np.float32)
        image = np.nan_to_num(image)
        low, high = np.percentile(image, [1, 99])
        if high <= low:
            high = low + 1.0
        image = np.clip((image - low) / (high - low), 0, 1)
        tensor = torch.from_numpy(image)[None, None]
        tensor = F.interpolate(tensor, size=(256, 256), mode="bilinear", align_corners=False)
        tensor = tensor.repeat(1, 3, 1, 1)[0]
        return tensor * 2 - 1


def index_sequences(database):
    sequences = sorted(database.rglob("*half_sequence.nii.gz"))
    if not sequences:
        sequences = sorted(path for path in database.rglob("*.nii.gz") if "_gt" not in path.name and path.name.endswith((".nii.gz",)))
        sequences = [path for path in sequences if "half_sequence" in path.name or path.name.endswith("_ED.nii.gz") or path.name.endswith("_ES.nii.gz")]
    items = []
    for path in sequences:
        shape = nib.load(str(path)).header.get_data_shape()
        if len(shape) == 2:
            items.append((path, 0))
        elif len(shape) >= 3:
            frames = int(shape[-1])
            for frame in range(frames):
                items.append((path, frame))
    if not items:
        raise FileNotFoundError("No CAMUS image volumes found in " + str(database))
    return items


def split_items(items, database):
    train_ids, holdout = load_split(database)
    train, val = [], []
    for item in items:
        number = patient_number(item[0])
        if train_ids is None:
            (val if number > 450 else train).append(item)
        elif number in holdout:
            val.append(item)
        elif number in train_ids:
            train.append(item)
    if not train or not val:
        raise RuntimeError("Empty split: train %d val %d" % (len(train), len(val)))
    return train, val


def denoising_loss(model, clean):
    sigma_min, sigma_max, sigma_data = 0.1, 80.0, 0.5
    log_sigma = torch.empty(clean.shape[0], device=clean.device).uniform_(np.log(sigma_min), np.log(sigma_max))
    sigma = log_sigma.exp()
    noisy = clean + torch.randn_like(clean) * sigma.view(-1, 1, 1, 1)
    prediction = model.tweedie(noisy, sigma)
    weight = (sigma ** 2 + sigma_data ** 2) / (sigma * sigma_data) ** 2
    error = (prediction - clean).pow(2).flatten(1).mean(dim=1)
    return (weight * error).mean()


def save_preview(model, batch, path, noise):
    model.eval()
    with torch.no_grad():
        sigma = torch.full((batch.shape[0],), 1.0, device=batch.device)
        noisy = batch + noise
        restored = model.tweedie(noisy, sigma).clamp(-1, 1)
    model.train()
    panel = torch.cat([batch, noisy.clamp(-1, 1), restored], dim=0)
    from torchvision.utils import save_image
    save_image(panel * 0.5 + 0.5, path, nrow=batch.shape[0])


def main():
    root = Path(os.environ.get("CAMUS_ROOT", str(Path(__file__).resolve().parents[2] / "runs/finetune")))
    database = find_database(root / "data")
    items = index_sequences(database)
    train_items, val_items = split_items(items, database)
    print("frames train", len(train_items), "val", len(val_items), flush=True)

    device = "cuda"
    torch.manual_seed(42)
    model = get_model(name="ddpm", device=device, requires_grad=True, model_config={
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
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.0)

    train_loader = DataLoader(
        CamusFrames(train_items), batch_size=4, shuffle=True, num_workers=4,
        drop_last=True, pin_memory=True, persistent_workers=True,
    )
    val_loader = DataLoader(CamusFrames(val_items), batch_size=4, shuffle=False, num_workers=2)
    preview_batch = next(iter(val_loader)).to(device)
    preview_noise = torch.randn_like(preview_batch)
    out = root / "checkpoints"
    out.mkdir(parents=True, exist_ok=True)
    save_preview(model, preview_batch, out / "preview_before.png", preview_noise)

    steps = int(os.environ.get("CAMUS_STEPS", "2000"))
    step = 0
    losses = []
    while step < steps:
        for batch in train_loader:
            batch = batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = denoising_loss(model, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            losses.append(float(loss.detach()))
            if step == 1 or step % 20 == 0:
                recent = sum(losses[-20:]) / len(losses[-20:])
                print("step", step, "loss", round(recent, 5), flush=True)
            if step >= steps:
                break

    state = model.model.model.state_dict()
    torch.save(state, out / "ffhq256_camus.pt")
    (out / "train_log.json").write_text(json.dumps({
        "steps": step,
        "train_frames": len(train_items),
        "val_frames": len(val_items),
        "lr": 1e-5,
        "final_loss": losses[-1],
        "mean_loss_last_100": sum(losses[-100:]) / len(losses[-100:]),
        "checkpoint": str(out / "ffhq256_camus.pt"),
        "source": "CAMUS public NIfTI, Leclerc et al. IEEE TMI 2019",
    }, indent=2) + "\n")
    save_preview(model, preview_batch, out / "preview_after.png", preview_noise)
    print("wrote", out / "ffhq256_camus.pt", flush=True)


if __name__ == "__main__":
    main()
