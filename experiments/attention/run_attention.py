"""DAPS with attention-guided Langevin, kept outside the DAPS source tree.

Attention does two things, matching the sampler we described:

1. Several trajectories explore while the noise is still high. Each one is
   scored by its correlation with the denoiser proposal plus the posterior
   (measurement fit and prior). The highest score is kept.
2. After that choice, each Langevin step is reweighted by a spatial
   correlation between the current image and the posterior gradient, with
   weights scaled to keep the same average step length.
"""

import os
import sys
from pathlib import Path

DAPS_ROOT = os.environ.get("DAPS_ROOT", str(Path(__file__).resolve().parents[2] / "vendor/daps"))
sys.path.insert(0, DAPS_ROOT)

import torch
import torch.nn.functional as F

import cores.mcmc as mcmc_mod


def _repeat_batch(tensor, copies):
    if tensor is None or copies == 1 or tensor.shape[0] == copies:
        return tensor
    if tensor.shape[0] != 1:
        raise RuntimeError("attention particles expect a batch of one image")
    return tensor.repeat(copies, *([1] * (tensor.ndim - 1)))


def _cosine(left, right):
    return F.cosine_similarity(left.flatten(1), right.flatten(1), dim=1, eps=1e-6)


def spatial_gate(image, direction):
    """Per-pixel correlation between the image and the update direction.

    The weights stay positive and average to 1, so the step keeps its length
    and is concentrated where the direction agrees with the image.
    """
    centered_image = image - image.mean(dim=1, keepdim=True)
    centered_direction = direction - direction.mean(dim=1, keepdim=True)
    correlation = (centered_image * centered_direction).sum(dim=1, keepdim=True)
    correlation = correlation / (
        centered_image.norm(dim=1, keepdim=True).clamp_min(1e-6)
        * centered_direction.norm(dim=1, keepdim=True).clamp_min(1e-6)
    )
    weight = torch.sigmoid(correlation / 0.5)
    return weight / weight.mean(dim=(2, 3), keepdim=True).clamp_min(1e-6)


def _diagnostic_psnr(prediction, ground_truth):
    restored = (prediction * 0.5 + 0.5).clamp(0, 1)
    original = (ground_truth * 0.5 + 0.5).clamp(0, 1)
    mse = (restored - original).pow(2).flatten(1).mean(dim=1).clamp_min(1e-12)
    return -10.0 * torch.log10(mse)


class AttentionMCMCSampler(mcmc_mod.MCMCSampler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.spatial_on = False

    def score_fn(self, x, x0hat, model, xt, operator, measurement, sigma):
        score, loss = super().score_fn(x, x0hat, model, xt, operator, measurement, sigma)
        if self.spatial_on:
            score = spatial_gate(x, score).detach() * score
        return score, loss


mcmc_mod.MCMCSampler = AttentionMCMCSampler

import sampler as sampler_mod


class AttentionDAPS(sampler_mod.DAPS):
    def sample(self, model, x_start, operator, measurement, evaluator=None, record=False, verbose=False, **kwargs):
        if os.environ.get("DAPS_ATTENTION", "0") != "1":
            return super().sample(
                model, x_start, operator, measurement, evaluator, record=record, verbose=verbose, **kwargs
            )

        particles = int(os.environ.get("DAPS_ATTN_PARTICLES", "4"))
        requested_switch = int(os.environ.get("DAPS_ATTN_SWITCH", "80"))
        total = self.annealing_scheduler.num_steps - 1
        switch = min(requested_switch, max(total - 1, 0))
        ground_truth = kwargs.get("gt")

        xt = torch.randn(particles, *x_start.shape[1:], device=x_start.device, dtype=x_start.dtype)
        xt = xt * self.annealing_scheduler.get_prior_sigma()
        measurement_now = _repeat_batch(measurement, particles)
        ground_truth_now = _repeat_batch(ground_truth, particles)
        chosen = None

        for step in range(total):
            sigma = self.annealing_scheduler.sigma_steps[step]
            with torch.no_grad():
                diffusion_scheduler = sampler_mod.get_diffusion_scheduler(
                    **self.diffusion_scheduler_config, sigma_max=sigma
                )
                denoiser = sampler_mod.DiffusionPFODE(model, diffusion_scheduler, solver="euler")
                x0hat = denoiser.sample(xt)

            self.mcmc_sampler.spatial_on = chosen is not None
            x0y = self.mcmc_sampler.sample(
                xt, model, x0hat, operator, measurement_now, sigma, step / self.annealing_scheduler.num_steps
            )
            if torch.isnan(x0y).any():
                x0y = torch.nan_to_num(x0y)

            if chosen is None and step >= switch:
                loss = operator.loss(x0y, measurement_now)
                prior = (x0y - x0hat).pow(2).flatten(1).sum(dim=1)
                correlation = _cosine(x0y, x0hat)
                sigma_value = torch.as_tensor(sigma, device=x0y.device, dtype=x0y.dtype).clamp_min(1e-6)
                logits = (
                    -loss / (2 * self.mcmc_sampler.tau ** 2)
                    - prior / (2 * sigma_value ** 2)
                    + correlation
                )
                chosen = int(torch.argmax(logits).item())
                observed = ""
                if ground_truth_now is not None:
                    with torch.no_grad():
                        scores = _diagnostic_psnr(x0y, ground_truth_now)
                    observed = " psnr=" + ",".join(f"{value:.2f}" for value in scores.tolist())
                print(
                    "attention-choice step", step,
                    "particle", chosen,
                    "corr", ",".join(f"{value:.3f}" for value in correlation.tolist()),
                    "logit", ",".join(f"{value:.3f}" for value in logits.tolist()),
                    observed,
                    flush=True,
                )
                x0y = x0y[chosen:chosen + 1]
                measurement_now = _repeat_batch(measurement, 1)
                ground_truth_now = _repeat_batch(ground_truth, 1)

            if step != self.annealing_scheduler.num_steps - 1:
                xt = x0y + torch.randn_like(x0y) * self.annealing_scheduler.sigma_steps[step + 1]
            else:
                xt = x0y
        return xt


sampler_mod.DAPS = AttentionDAPS


if __name__ == "__main__":
    import runpy
    runpy.run_path(os.path.join(DAPS_ROOT, "posterior_sample.py"), run_name="__main__")
