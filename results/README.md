# Experiment tables

Each cell shows **paper → DeepIMG**. Higher PSNR (dB) and SSIM are better. Lower
LPIPS is better. Each team mean uses 100 images. [Read the evaluation
protocol](../docs/methods.md) before comparing methods.

## FFHQ

| Task | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
| --- | --- | ---: | ---: | ---: |
| Super-resolution ×4 | DDiff | 30.07 → 29.77 | 0.824 → 0.817 | 0.211 → 0.218 |
| Super-resolution ×4 | DAPS | 29.07 → 29.37 | 0.818 → 0.782 | 0.177 → 0.193 |
| Box inpainting | DDiff | 24.88 → 24.79 | 0.831 → 0.832 | 0.110 → 0.113 |
| Box inpainting | DAPS | 24.07 → 24.70 | 0.814 → 0.747 | 0.133 → 0.176 |
| Random inpainting | DDiff | 33.08 → 32.81 | 0.877 → 0.875 | 0.050 → 0.052 |
| Random inpainting | DAPS | 31.12 → 30.73 | 0.844 → 0.801 | 0.098 → 0.159 |
| Gaussian deblurring | DDiff | 28.87 → 28.64 | 0.800 → 0.794 | 0.119 → 0.120 |
| Gaussian deblurring | DAPS | 29.19 → 29.59 | 0.817 → 0.786 | 0.165 → 0.179 |
| Motion deblurring | DDiff | 28.24 → 27.85 | 0.785 → 0.775 | 0.129 → 0.127 |
| Motion deblurring | DAPS | 29.66 → 31.65 | 0.847 → 0.836 | 0.157 → 0.138 |
| Phase retrieval | DDiff | 29.94 → 29.40 | 0.816 → 0.795 | 0.120 → 0.138 |
| Phase retrieval | DAPS | 30.63 → 29.85 | 0.851 → 0.772 | 0.139 → 0.179 |
| Nonlinear deblurring | DDiff | 31.48 → 31.43 | 0.873 → 0.870 | 0.120 → 0.122 |
| Nonlinear deblurring | DAPS | 28.29 → 28.51 | 0.783 → 0.762 | 0.155 → 0.192 |
| HDR | DDiff | 26.05 → 25.63 | 0.873 → 0.868 | 0.129 → 0.134 |
| HDR | DAPS | 27.12 → 27.68 | 0.752 → 0.841 | 0.162 → 0.161 |

## ImageNet

| Task | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
| --- | --- | ---: | ---: | ---: |
| Super-resolution ×4 | DDiff | 25.81 → 25.78 | 0.656 → 0.656 | 0.396 → 0.398 |
| Super-resolution ×4 | DAPS | 25.89 → 25.48 | 0.694 → 0.638 | 0.276 → 0.293 |
| Box inpainting | DDiff | 21.15 → 21.13 | 0.743 → 0.745 | 0.240 → 0.239 |
| Box inpainting | DAPS | 21.43 → 21.23 | 0.725 → 0.716 | 0.214 → 0.225 |
| Random inpainting | DDiff | 28.39 → 28.38 | 0.758 → 0.757 | 0.136 → 0.136 |
| Random inpainting | DAPS | 28.44 → 27.37 | 0.775 → 0.726 | 0.135 → 0.188 |
| Gaussian deblurring | DDiff | 22.29 → 22.09 | 0.471 → 0.454 | 0.415 → 0.426 |
| Gaussian deblurring | DAPS | 26.15 → 25.93 | 0.684 → 0.659 | 0.253 → 0.268 |
| Motion deblurring | DDiff | 24.16 → 24.15 | 0.585 → 0.582 | 0.242 → 0.248 |
| Motion deblurring | DAPS | 27.86 → 28.63 | 0.766 → 0.769 | 0.196 → 0.175 |
| Phase retrieval | DDiff | 18.54 → 18.31 | 0.494 → 0.378 | 0.262 → 0.502 |
| Phase retrieval | DAPS | 25.78 → 20.15 | 0.743 → 0.433 | 0.254 → 0.409 |
| Nonlinear deblurring | DDiff | 29.68 → 29.65 | 0.805 → 0.804 | 0.207 → 0.208 |
| Nonlinear deblurring | DAPS | 27.73 → 27.29 | 0.724 → 0.721 | 0.169 → 0.213 |
| HDR | DDiff | 26.50 → 24.16 | 0.800 → 0.797 | 0.108 → 0.213 |
| HDR | DAPS | 26.30 → 26.25 | 0.717 → 0.828 | 0.175 → 0.168 |

## BlindDPS on FFHQ

Paper and team sample counts differ. The team values come from slide 46 of the
26 November presentation.

| Blur | Source | Images | FID ↓ | LPIPS ↓ | PSNR ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| Motion | Paper | 1000 | 29.49 | 0.281 | 22.24 |
| Motion | Team slides | 100 | 64.27 | 0.178 | 22.83 |
| Gaussian | Paper | 1000 | 27.36 | 0.233 | 24.77 |
| Gaussian | Team slides | 100 | 47.97 | 0.113 | 26.20 |

## Simulated ultrasound

Measurement → reconstruction, cases 1–3. The two evaluation pipelines use
different intensity ranges.

| Method | Signal | PSNR ↑ | SSIM ↑ |
| --- | --- | ---: | ---: |
| DDiff | B-mode | 14.43 → 7.20 | 0.187 → 0.060 |
| DDiff | RF | 13.53 → 4.86 | -0.009 → 0.007 |
| DAPS | B-mode | 16.37 → 7.85 | 0.279 → 0.056 |
| DAPS | RF | 19.49 → 8.22 | 0.181 → 0.042 |

## DAPS fine-tuning

Mean reconstruction PSNR in dB on cases 1–3. Variants use channel averaging and
adapted weights. See [training notes](../docs/ultrasound.md).

| Run | B-mode | RF |
| --- | ---: | ---: |
| `simu` | 5.56 | 8.24 |
| `simu_us` | 5.80 | 8.67 |
| `simu_us_v2` | 5.79 | 8.71 |
| `simu_us_v3` | 5.51 | 8.20 |
| `simu_us_v4` | 5.72 | 8.62 |

## Attention pilot

Eight FFHQ inputs per setting, one draw per input.

| Setting | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: |
| `gaussian_attention` | 27.64 | 0.764 | 0.198 |
| `gaussian_baseline100` | 27.90 | 0.751 | 0.196 |
| `gaussian_baseline40` | 27.85 | 0.771 | 0.193 |
| `phase_attention` | 14.89 | 0.455 | 0.589 |
| `phase_baseline100` | 25.91 | 0.711 | 0.235 |
| `phase_baseline40` | 17.92 | 0.443 | 0.464 |
