# Methods and evidence

[Overview](../README.md) · [Tables](../results/README.md) · [Run the
code](reproduce.md)

We observe *y* = *A*(*x*) + *n*. The operator *A* describes the acquisition or
corruption process. Multiple images can agree with the same observation. A
diffusion model supplies a prior over plausible images. The three methods differ
in how they use that prior and what they assume about *A*.

## DDiff

[Kim, Levy and Wetzstein, *Dual Ascent Diffusion for Inverse Problems*, arXiv
v2](https://arxiv.org/abs/2505.17353v2) ·
[Code](https://github.com/SoniaMinseoKim/ddiff-cvpr)

DDiff seeks a high-posterior solution. One variable follows a denoiser proposal
and another receives a measurement-consistency correction. A dual variable
accumulates their disagreement across iterations. This lets a later update
respond to a persistent mismatch. The experiment uses the pixel-space ADMM/DDIM
implementation, 1,000 steps, noise standard deviation 0.05 and the
[task-specific scales](../methods/ddiff/tasks.json).

We used the first 100 sorted files per dataset, indices 49000–49099. The exact
random subset from the paper is unknown. We resized FFHQ before the center crop
to preserve the field of view. The working copy also avoids repeated CUDA cache
clearing in phase retrieval. For that task the runner selects the highest-PSNR
reconstruction of five draws and evaluates all three metrics on it. Only the
selected values survive in the exported CSV.

Two corrections matter when auditing ImageNet results.

1. The first box-inpainting run used the default step threshold 90. The rerun of
   all 100 cases used 500, following Table 6. Mean PSNR changed from 15.29 to
   21.13 dB.
2. The first HDR aggregate had 98 cases. Images 49006 and 49091 finished on CPU
   with seed 20261119 and a check that skips a zero-gradient measurement update.
   The full mean is 24.16 dB. These two cases used a different execution path.

The export combines the original per-image records with the 100 corrected box
records and all 100 final HDR completion records. Display PNGs may be
independently normalized. The tables use recorded tensor metrics. No measurement
residual was inferred from a PNG.

## DAPS

[Zhang et al., *Improving Diffusion Inverse Problem Solving with Decoupled Noise
Annealing*, arXiv v3](https://arxiv.org/abs/2407.01521v3) ·
[Code](https://github.com/zhangbingliang2019/DAPS)

At each noise level, DAPS estimates a clean image, samples around that estimate
using a likelihood term and a local prior, then adds fresh noise at the next
level. This resampling can change the trajectory substantially after an early
error. In the pixel-space runs the inner sampler uses Langevin dynamics. The
[recorded commands](../methods/daps/commands.json) specify 200 annealing steps
and five diffusion steps, batch size one, and no stored trajectories. The
upstream default seed is 42.

The exports contain four draws per phase-retrieval image and one elsewhere.
Following the upstream evaluator, we take the maximum PSNR, maximum SSIM and
minimum LPIPS **separately for each image**, then average across images. These
optima can describe different samples. The four draws remain available for
alternative analyses. The compatibility patch reduces the LPIPS evaluation batch
size, avoids hidden intermediate scoring and updates dependency declarations.

## BlindDPS

[Chung et al., *Parallel Diffusion Models of Operator and Image for Blind
Inverse Problems*, arXiv v1](https://arxiv.org/abs/2211.10656v1) ·
[Code](https://github.com/BlindDPS/blind-dps)

BlindDPS estimates the image and an unknown degradation operator jointly.
Separate diffusion models propose an image and blur kernel. A shared observation
error guides both updates. The kernel can absorb image errors, which is why a
full evaluation also needs kernel fidelity. The article reports kernel MSE and
maximum normalized convolution as well as image metrics.

[Team aggregates](../results/blinddps.csv) were transcribed from slide 46 of the
26 November 2026 team presentation. The paper's Table 1 supplies the FFHQ
reference rows. FID is sensitive to sample count. The 100-image FID scores
cannot establish a ranking against the 1,000-image paper experiment. The cluster
contained the demo code, notebook and metric validation, without the team's
original Colab predictions. The included launcher supports new evaluations. Its
PNG-based PSNR and VGG LPIPS cannot establish the exact historical scoring
pipeline.

## Reading the tables

- **PSNR** reports pixel error in dB relative to an intensity range. **SSIM**
  compares local structure, contrast and luminance. Higher is better for each.
- **LPIPS** compares features from a pretrained network. Lower is better. DDiff
  uses AlexNet, DAPS uses PIQ's LPIPS implementation. Comparing each
  implementation with its own paper is more informative than ranking their raw
  LPIPS scores.
- **FID** compares feature distributions across image sets. Only BlindDPS has
  team FID values in this release.

[Published values](../results/published.csv) use the main pixel rows of Table 1
in **each method's own paper**. The [natural-image
export](../results/natural.csv) has 1,600 DDiff selections and 2,200 DAPS draws.
For DDiff, run 1 means the retained result. Image IDs identify the ordered
evaluation inputs. No source photographs are included.

## Follow-up work

The [attention pilot](../experiments/attention) tests four candidate
trajectories followed by spatially weighted Langevin updates on eight FFHQ
inputs. At 40 inner steps, phase retrieval averaged 14.89 dB with attention and
17.92 dB without it. This small pilot does not establish a general effect. The
[ultrasound experiments](ultrasound.md) test a different intervention, adapting
the denoiser.

[Le, Kouamé and Pham, *GLUS: Guidance Loss Driven Plug-and-Play Diffusion for
Ultrasound Image Super-Resolution*](https://hal.science/hal-05388086) motivates
a future guidance-loss experiment. GLUS is background literature here.

## Attribution and reuse

The team maintains the launchers, adaptation code, result summaries and
documentation in this repository. Upstream software remains with its authors.
The [setup script](../scripts/setup.py) identifies exact source revisions,
including [BKSE](https://github.com/VinAIResearch/blur-kernel-space-exploring)
and [motionblur](https://github.com/LeviBorodenko/motionblur). DAPS carries its
[upstream license](../methods/daps/UPSTREAM-LICENSE). The pinned DDiff and
BlindDPS roots have no standalone license file. Check permission before
redistributing their code or weights. Dataset access terms apply separately. No
blanket reuse license is granted here.
