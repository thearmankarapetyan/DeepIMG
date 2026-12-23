"""Compute PSNR and VGG LPIPS on the upstream PNG exports."""
import csv
import json
from pathlib import Path
import sys


def save_blind_metrics(directory):
    import numpy as np
    import torch
    import lpips
    import matplotlib.pyplot as plt
    from skimage.metrics import peak_signal_noise_ratio
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    metric = lpips.LPIPS(net='vgg').to(device).eval()
    references = sorted((directory / 'label').glob('img_*.png'))
    if not references:
        raise RuntimeError('No reference images found for BlindDPS metrics.')
    rows = []
    for reference in references:
        reconstruction = directory / 'recon' / reference.name
        original = plt.imread(reference)[:, :, :3]
        restored = plt.imread(reconstruction)[:, :, :3]
        if original.shape != restored.shape:
            raise RuntimeError('Reference/reconstruction sizes differ: ' + reference.name)
        psnr = float(peak_signal_noise_ratio(original, restored, data_range=1.0))
        x = torch.from_numpy(original.copy()).permute(2, 0, 1)[None].to(device) * 2 - 1
        y = torch.from_numpy(restored.copy()).permute(2, 0, 1)[None].to(device) * 2 - 1
        with torch.no_grad():
            distance = float(metric(y, x).item())
        row = dict(Image=reference.name, PSNR=psnr, LPIPS_VGG=distance)
        rows.append(row)
        print(row, flush=True)
    with (directory / 'image_quality_metrics.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=['Image', 'PSNR', 'LPIPS_VGG'])
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(images=len(rows), lpips_backbone='vgg',
                   PSNR=float(np.mean([row['PSNR'] for row in rows])),
                   LPIPS_VGG=float(np.mean([row['LPIPS_VGG'] for row in rows])))
    (directory / 'metrics_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(summary, flush=True)
    return summary


if __name__ == "__main__":
    save_blind_metrics(Path(sys.argv[1]))
