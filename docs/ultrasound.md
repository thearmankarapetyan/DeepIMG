# Ultrasound transfer

[Paired images](../README.md) · [All metrics](../results/ultrasound.csv) · [Run instructions](reproduce.md)

The inputs are ultrasound measurements and their point spread functions (PSFs). A PSF describes how a point appears after acquisition. Radiofrequency (RF) data keep oscillations around zero, while B-mode displays echo intensity. Resizing both signals and repeating gray values over three channels makes them acceptable inputs to the FFHQ network. It does not make the physics equivalent.

## Which cases enter the mean?

| Subset in the CSV | Cases per method | Interpretation |
|---|---:|---|
| paired | 6 | Simulations 1–3, each in RF and B-mode. These are the headline results. |
| duplicate | 2 | The saved measurements and references for simulation 4 match those of simulation 3 byte for byte. |
| fitted | 2 | Cases 5–6 use a Gaussian kernel fitted using the reference. This gives the operator privileged information. |
| synthetic | 1 | Case 7 uses a simulated kidney reference and a supplied PSF. The code generates a noisy measurement. |
| no_reference | 10 | Four acquisition folders plus a wire phantom, in two representations. Only exploratory contrast scores are available. |

### Measurement model

Both pipelines take the **absolute value** of the PSF before cropping to its support, using a 1% peak threshold. They interpolate the kernel to the input scale, limit the longest dimension to 81, enforce nonnegative values, pad to odd dimensions and normalize. The final operator uses reflective padding and depthwise cross-correlation. This preprocessing discards RF sign information before the final clipping step. A signed RF model would need a different normalization rule as well as a change to the clipping step.

| B-mode PSF, simulation 1 | RF PSF, simulation 1 |
|:--:|:--:|
| <img src="../assets/bmode_psf.png" width="115" alt="Estimated B-mode kernel"> | <img src="../assets/rf_psf.png" width="115" alt="Effective RF kernel"> |

For DDiff, the sampler uses scale 2.9 and forward step 50. For DAPS, the ultrasound run reduces the schedule to 40 annealing steps, two diffusion steps and 40 Langevin updates with learning rate 0.0001. Both use the FFHQ prior at 256 × 256. These settings differ from the natural-image benchmarks.

### Scoring

DDiff uses the reference's peak-to-peak range, a five-pixel SSIM window and AlexNet LPIPS. DAPS maps values to [0, 1], clamps them and evaluates PSNR and SSIM with PIQ at range 1. DAPS replaces nonfinite values with zero before scoring. Empty cells indicate unavailable metrics. No scalar score certifies anatomical accuracy.

For example, the same first RF input scores **16.24 dB under DDiff's convention** and **19.22 dB under DAPS's convention**. The respective reconstructions score 7.17 and 10.60 dB. The first B-mode input goes from 14.20 to 7.75 dB under DDiff and from 15.29 to 4.57 dB under DAPS. The source of each row is the corresponding method's own export. The DAPS export reused some earlier completed images.

### Controls and contrast

The [control experiment](../results/controls.csv) applies the eight DDiff degradations to 11 ultrasound references. Gaussian deblurring on the three distinct pairs reaches 20.40 dB in B-mode and 23.15 dB in RF. The input generation changed along with the operator. This motivates testing the acquisition model, but it does not isolate the reason for the gap.

On the synthetic kidney, DDiff changes PSNR from 22.09 to 22.65 dB and DAPS from 24.73 to 25.34 dB. A single synthetic case is weak evidence for transfer to acquired data.

With no reference, we compare the central third of the image to strips along its borders using the absolute mean difference divided by the square root of the sum of variances, expressed as 20 log₁₀ of the ratio. On the first carotid acquisition, DDiff changes this contrast-to-noise ratio from −5.44 to −11.02 dB in B-mode and −8.66 to −19.97 dB in RF. The regions are fixed and may cross different structures. No patient images are distributed.

## DAPS fine-tuning

[Five run summaries](../results/finetuning.csv) · [Training record](../results/training_v4.json) · [Code](../experiments/finetune)

The first run used CAMUS. The latest recorded variant, **simu_us_v4**, used CAMUS cardiac ultrasound, BUSI, FETAL_PLANES_DB and synthetic speckle. Training used 17,439 CAMUS frames, 566 BUSI images and 7,129 fetal images, with 25,134 synthetic examples per epoch. The course simulations were excluded from training. The code uses the official fetal split and holds out every tenth BUSI image, so patient independence cannot be assumed across all datasets.

The objective averages the denoiser's color channels and uses unweighted mean squared error over the 40 noise levels. A 21-image validation panel selected step 4,500, with loss decreasing from 0.09518 to 0.08761. Training stopped at step 7,000. Inference also forces the denoised channels to agree. Because this changes two things at once, the scores cannot isolate the effect of training alone.

On simulations 1–3, mean RF PSNR changed from 8.22 to 8.62 dB relative to the original DAPS run. B-mode fell from 7.85 to 5.72 dB. The earlier variants are retained as historical scores. Only the CAMUS and latest mixed-data training scripts were available.

## Next experiments

1. Compare signed RF operators by predicting measurements from known references before denoising.
2. Fix the data range and SSIM settings across methods. Save native tensors and measurement residuals for each draw.
3. Separate channel averaging from weight adaptation with a matched ablation. Reserve unseen patients for testing, and compare with a classical deconvolution baseline.
4. Test a GLUS-inspired guidance term with the same inputs, random seeds and stopping criteria.
