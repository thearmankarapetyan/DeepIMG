"""Synthetic ultrasound frames for the fine-tune.

Each image is its own scatterer field: tissue, a darker organ-shaped region,
anechoic cysts, and a few bright wires. A random PSF turns that field into
speckle. Half of the draws are the radiofrequency image and half are the
log envelope. The course simulation files are never read.
"""

import numpy as np
from scipy.ndimage import convolve
from scipy.signal import hilbert


def speckle_field(seed, size=256):
    """Return the normalized image and the PSF that formed its speckle."""
    rng = np.random.default_rng(int(seed))
    scatter = rng.standard_normal((size, size)).astype(np.float32)
    scatter *= rng.random((size, size)) < rng.uniform(0.05, 0.25)
    yy, xx = np.mgrid[0:size, 0:size]

    cy, cx = rng.uniform(0.3, 0.7, size=2) * size
    ry, rx = rng.uniform(0.18, 0.38, size=2) * size
    organ = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0
    scatter *= np.where(organ, rng.uniform(1.4, 3.0), rng.uniform(0.25, 0.8)).astype(np.float32)
    sinus = ((yy - cy) / (ry * 0.45)) ** 2 + ((xx - cx) / (rx * 0.35)) ** 2 <= 1.0
    scatter *= np.where(sinus, 0.12, 1.0).astype(np.float32)

    for _ in range(int(rng.integers(1, 5))):
        center_y, center_x = rng.uniform(0.12, 0.88, size=2) * size
        radius = float(rng.uniform(6.0, 26.0))
        cyst = (yy - center_y) ** 2 + (xx - center_x) ** 2 <= radius ** 2
        scatter = np.where(cyst, scatter * 0.02, scatter)

    for _ in range(int(rng.integers(2, 7))):
        y0 = int(rng.integers(4, size - 4))
        x0 = int(rng.integers(4, size - 4))
        length = int(rng.integers(1, 16))
        bright = float(rng.uniform(8.0, 22.0)) * float(rng.choice([-1.0, 1.0]))
        for offset in range(length):
            if rng.random() < 0.5:
                y, x = y0, min(size - 1, x0 + offset)
            else:
                y, x = min(size - 1, y0 + offset), x0
            scatter[y, x] += bright

    sigma_y = float(rng.uniform(0.45, 2.2))
    sigma_x = float(rng.uniform(0.35, 1.6))
    radius = int(max(3, np.ceil(3.0 * max(sigma_y, sigma_x))))
    gy, gx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    kernel = np.exp(-0.5 * ((gy / sigma_y) ** 2 + (gx / sigma_x) ** 2)).astype(np.float32)
    kernel /= kernel.sum()
    radio = convolve(scatter, kernel, mode="reflect")

    if rng.random() < 0.5:
        envelope = np.abs(hilbert(radio, axis=0)).astype(np.float32)
        image = np.log10(envelope + 1e-6)
    else:
        image = radio
    image = np.nan_to_num(image).astype(np.float32)
    low, high = np.percentile(image, [1, 99])
    if high <= low:
        high = low + 1.0
    image = np.clip((image - low) / (high - low), 0.0, 1.0)
    return image, kernel


def speckle_image(seed, size=256):
    image, _kernel = speckle_field(seed, size)
    return image
