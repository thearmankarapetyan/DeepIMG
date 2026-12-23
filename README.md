# DeepIMG

Diffusion models for inverse imaging and ultrasound reconstruction

Master IAFA · Université de Toulouse · IRIT · 2026–2027 capstone

[Experiment tables](results/README.md) · [Reproduction guide](docs/reproduce.md)
· [Methods and papers](docs/methods.md) · [Ultrasound study](docs/ultrasound.md)
· [Results notebook](notebooks/results.ipynb)

Can a diffusion model trained on faces recover the structure of an ultrasound
image? We first reproduced natural-image experiments from three papers, then
tested DDiff and DAPS on simulated and real ultrasound measurements. **Both
methods reduced mean PSNR on the three distinct paired simulations.**
Fine-tuning the DAPS denoiser improved some RF scores, but the original
measurements remained closer to the references.

## What the reconstructions look like

Simulation 1, with a 256 × 256 input and the same grayscale measurements for
both methods. The last row uses the fourth ultrasound fine-tune with channel
averaging.

| Stage | B-mode | RF |
| :--- | :---: | :---: |
| Reference | ![B-mode reference](assets/bmode_reference.png) | ![RF reference](assets/rf_reference.png) |
| Measurement | ![B-mode input](assets/bmode_measurement.png) | ![RF input](assets/rf_measurement.png) |
| DDiff | ![DDiff B-mode](assets/bmode_reconstruction.png) | ![DDiff RF](assets/rf_reconstruction.png) |
| DAPS | ![DAPS B-mode](assets/bmode_daps.png) | ![DAPS RF](assets/rf_daps.png) |
| DAPS fine-tuned | ![Adapted B-mode](assets/bmode_v4.png) | ![Adapted RF](assets/rf_v4.png) |

The small circular target near the bottom of the reference is hard to
distinguish in the B-mode reconstructions. The color in the DAPS output is an
artifact of the three-channel model. The RF reconstructions amplify horizontal
bands.

| Pipeline | Signal | Input PSNR | Output PSNR | Input SSIM | Output SSIM |
| --- | --- | ---: | ---: | ---: | ---: |
| DDiff | B-mode | 14.43 | 7.20 | 0.187 | 0.060 |
| DDiff | RF | 13.53 | 4.86 | −0.009 | 0.007 |
| DAPS | B-mode | 16.37 | 7.85 | 0.279 | 0.056 |
| DAPS | RF | 19.49 | 8.22 | 0.181 | 0.042 |

Means over simulations 1–3. PSNR is in dB. **Compare input and output within
each row.** The two pipelines use different intensity ranges and SSIM
implementations. [Evaluation details and controls](docs/ultrasound.md)

## Reproducing the papers

![PSNR differences for eight tasks on FFHQ and ImageNet. The largest drops are
DAPS phase retrieval and DDiff HDR on ImageNet.](assets/psnr.png)

- **DDiff** came within 0.24 dB of the paper on seven of eight ImageNet tasks.
  HDR reached 24.16 dB against 26.50 dB. For phase retrieval the PSNR gap was
  small, yet LPIPS rose from 0.262 to 0.502.
- **DAPS** reached 20.15 dB on ImageNet phase retrieval against 25.78 dB in the
  paper. On FFHQ motion deblurring it reached 31.65 dB against 29.66 dB. Image
  selection, operators and scoring can all affect these gaps.
- **BlindDPS** reached 22.83 dB for motion blur and 26.20 dB for Gaussian blur
  on 100 FFHQ images, according to the team's November presentation. The paper
  used 1,000 images. We have the summary, with no per-image Colab export or
  verified ultrasound run.

[All 32 DDiff and DAPS comparisons, BlindDPS scores and follow-up experiments
→](results/README.md)

## Explore the results

From the repository root, use Python 3.9+ to rebuild the tables and run the
checks. No model downloads or GPU are required.

```bash
python scripts/report.py --write
python -m unittest discover -s tests -v
```

To run inference, follow the [environment, dataset and SLURM
instructions](docs/reproduce.md). The repository contains the team's experiment
code, changes to the authors' implementations, numeric outputs and selected
simulated examples. The setup script fetches pinned upstream sources. Model
weights, raw datasets and patient images stay outside Git.

## Team

Kekeli Christ Keli (project lead), Aminata Ouattara, Arman Karapetyan, Gabriel
Negreiros and Youssef Mouhou.

**Supervisors** · Duong-Hung Pham and Denis Kouamé, IRIT.

This research prototype has no clinical validation. See the [paper references
and attribution](docs/methods.md) and [project citation](CITATION.cff).
