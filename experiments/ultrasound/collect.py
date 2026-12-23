"""Collect completed cases and report missing work explicitly."""
import csv
import json
from pathlib import Path
from statistics import mean


def csv_file(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


root = Path(__file__).resolve().parents[2] / "runs/ultrasound/ddiff/results"
ultrasound = []
for filename in sorted(root.glob("ultrasound_psf/*/*/*/metrics.json")):
    case = json.loads(filename.read_text())
    for image in ("measurement", "reconstruction"):
        metrics = case.pop(image)
        case.update({image + "_" + name: value for name, value in metrics.items()})
    ultrasound.append(case)

paper = []
totals = []
for marker in sorted(root.glob("paper_protocol/*/metrics.json")):
    folder = marker.parent
    with (folder / "image_quality_metrics.csv").open() as stream:
        rows = [dict(Task=folder.name, **row) for row in csv.DictReader(stream) if row["Image"].endswith(".png")]
    paper.extend(rows)
    averages = {key: mean(float(row[key]) for row in rows) for key in ("PSNR", "SSIM", "LPIPS")}
    totals.append(dict(Task=folder.name, Images=len(rows), **averages))

root.mkdir(exist_ok=True)
csv_file(root / "ultrasound_psf_metrics.csv", ultrasound)
csv_file(root / "paper_protocol_metrics.csv", paper)
csv_file(root / "paper_protocol_summary.csv", totals)
print(f"Ultrasound PSF cases: {len(ultrasound)}/21. Paper protocol cases: {len(paper)}/88.")
if len(ultrasound) != 21 or len(paper) != 88:
    raise SystemExit(1)
