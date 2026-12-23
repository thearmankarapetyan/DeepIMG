"""Stage ultrasound inputs using the preprocessing from the team's DAPS run."""
import json
from pathlib import Path

import numpy as np
from PIL import Image


repo = Path(__file__).resolve().parents[2]
root = repo / "runs/ultrasound/ddiff"
root.mkdir(parents=True, exist_ok=True)
import run_all as team

references = root / "references"
references.mkdir(exist_ok=True)
records = []
for case in team.build_cases():
    folder = root / "cases" / case["name"]
    folder.mkdir(parents=True, exist_ok=True)
    record = {key: case[key] for key in ("name", "kind", "source", "psf_source")}
    record["synthetic_measurement"] = bool(case.get("synthesize"))
    arrays = {"kernel": team.kernel_for(case)}
    for key in ("reference", "observation"):
        if case[key] is not None:
            arrays[key] = case[key][0].numpy()
    np.savez_compressed(folder / "input.npz", **arrays)
    if "reference" in arrays:
        pixels = ((arrays["reference"][0, 0] + 1) * 127.5).round().clip(0, 255)
        name = case["name"].replace("/", "_") + ".png"
        Image.fromarray(pixels.astype("uint8")).save(references / name)
    records.append(record)

if len(records) != 21 or len(list(references.glob("*.png"))) != 11:
    raise RuntimeError("Unexpected number of ultrasound cases or references")
(root / "cases.json").write_text(json.dumps(records, indent=2) + "\n")
print("Prepared 21 ultrasound deconvolution cases and 11 paper-protocol references")
