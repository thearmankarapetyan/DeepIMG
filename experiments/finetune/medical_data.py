import csv
from pathlib import Path

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MASK_DIRS = {"mask", "masks", "label", "labels", "gt", "ground_truth", "annotation", "annotations"}


def is_mask(path):
    name = path.name.lower()
    if "mask" in name or name.endswith("_gt.png") or name.endswith("_label.png"):
        return True
    return any(part.lower() in MASK_DIRS for part in path.parts)


def list_images(folder):
    paths = []
    for path in Path(folder).rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES and not is_mask(path):
            paths.append(path)
    return sorted(paths)


def _rows(path):
    raw = path.read_text(errors="ignore")
    if not raw.strip():
        return []
    sample = raw[:4000]
    delimiter = ";" if sample.count(";") > sample.count(",") else ","
    return list(csv.DictReader(raw.splitlines(), delimiter=delimiter))


def _image_column(rows, paths):
    names = {path.name.lower() for path in paths}
    stems = {path.stem.lower() for path in paths}
    best_name = None
    best_hits = 0
    for name in rows[0].keys():
        if name is None:
            continue
        hits = 0
        for row in rows[:40]:
            value = Path((row.get(name) or "").strip()).name.lower()
            if value in names or Path(value).stem.lower() in stems:
                hits += 1
        if hits > best_hits:
            best_hits = hits
            best_name = name
    return best_name if best_hits else None


def _split_column(rows):
    for name in rows[0].keys():
        if name is None:
            continue
        lowered = name.strip().lower()
        if lowered in {"train", "split", "subset", "set"}:
            return name
    return None


def _is_train(value):
    token = value.strip().lower()
    if token in {"1", "train", "training", "tr"}:
        return True
    if token in {"0", "test", "testing", "val", "validation", "holdout"}:
        return False
    return None


def official_split(folder, paths):
    by_name = {}
    by_stem = {}
    for path in paths:
        by_name.setdefault(path.name, path)
        by_stem.setdefault(path.stem, path)
    best = None
    for table in Path(folder).rglob("*.csv"):
        rows = _rows(table)
        if not rows:
            continue
        image_column = _image_column(rows, paths)
        split_column = _split_column(rows)
        if image_column is None or split_column is None:
            continue
        train, val = [], []
        for row in rows:
            name = Path((row.get(image_column) or "").strip()).name
            path = by_name.get(name) or by_stem.get(Path(name).stem)
            if path is None:
                continue
            flag = _is_train(row.get(split_column) or "")
            if flag is True:
                train.append(path)
            elif flag is False:
                val.append(path)
        if train and val and (best is None or len(train) + len(val) > best[0]):
            best = (len(train) + len(val), train, val, table.name)
    if best is None:
        return None
    return best[1], best[2], best[3]


def holdout_tenth(paths):
    train, val = [], []
    for index, path in enumerate(paths):
        (val if index % 10 == 0 else train).append(path)
    return train, val


def dataset_splits(medical_root):
    """Return {name: (train_paths, val_paths)} for each folder that has images."""
    root = Path(medical_root)
    found = {}
    if not root.is_dir():
        return found
    for folder in sorted(path for path in root.iterdir() if path.is_dir()):
        paths = list_images(folder)
        if not paths:
            continue
        official = official_split(folder, paths)
        if official is None:
            train, val = holdout_tenth(paths)
            rule = "every tenth image held out"
        else:
            train, val, table = official
            rule = "official table " + table
        found[folder.name] = (train, val, rule)
    return found
