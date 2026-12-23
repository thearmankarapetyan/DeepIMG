"""DAPS deconvolution on every IRIT ultrasound simu and vivo case.

The DAPS sources are not modified. Each source image is restored by its own
sampler.sample call. Grayscale is repeated to 3 channels only because the
FFHQ network requires 3 channels. Different photos are never stacked into
one tensor and never saved as one panel. Ground truth is used for metrics
and written as its own file.

Each image is resized to the FFHQ model resolution. Where the share gives a
PSF it is used. simu/5 and simu/6 have no PSF, so a Gaussian is fitted from
the ground truth to the observation. simu/7 has ground truth and a PSF but
no observation, so the observation is simulated as convolution plus noise.
In-vivo cases have no ground truth; an automatic center-versus-border CNR
is reported.
"""
import csv
import json
import os
import shutil
import sys
import traceback
from pathlib import Path

import numpy as np
import scipy.io
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import zoom
from scipy.signal import hilbert
from torchvision.utils import save_image

ROOT = Path(__file__).resolve().parents[2]
DAPS_ROOT = ROOT / "vendor/daps"
DATA = Path(os.environ.get("US_DATA", ROOT / "data/US_data")).resolve()
OUT = ROOT / "runs/ultrasound/daps"
SIZE = 256

sys.path.insert(0, str(DAPS_ROOT))

from eval import Evaluator, get_eval_fn
from forward_operator import Operator
from model import get_model
from sampler import get_sampler


class PSFBlur(Operator):
    def __init__(self, kernel, sigma=0.05):
        super().__init__(sigma=sigma)
        kernel = np.asarray(kernel, dtype=np.float64)
        kernel = np.clip(np.nan_to_num(kernel), 0, None)
        if kernel.sum() <= 0:
            raise RuntimeError('PSF has no positive mass.')
        kernel = kernel / kernel.sum()
        if kernel.shape[0] % 2 == 0 or kernel.shape[1] % 2 == 0:
            kernel = np.pad(kernel, ((0, kernel.shape[0] % 2 == 0), (0, kernel.shape[1] % 2 == 0)))
            kernel = kernel / kernel.sum()
        weight = torch.tensor(kernel, dtype=torch.float32)
        self.weight = weight.view(1, 1, *weight.shape).repeat(3, 1, 1, 1)
        self.kernel_shape = list(kernel.shape)

    def __call__(self, x):
        weight = self.weight.to(device=x.device, dtype=x.dtype)
        pad_h = weight.shape[-2] // 2
        pad_w = weight.shape[-1] // 2
        return F.conv2d(F.pad(x, (pad_w, pad_w, pad_h, pad_h), mode='reflect'), weight, groups=3)


def mat_array(path, key):
    raw = scipy.io.loadmat(path)
    if key not in raw:
        folded = {name.lower(): name for name in raw if not name.startswith('__')}
        if key.lower() in folded:
            key = folded[key.lower()]
        else:
            arrays = [name for name, value in raw.items()
                      if not name.startswith('__') and isinstance(value, np.ndarray) and np.squeeze(value).ndim == 2 and min(np.squeeze(value).shape) > 4]
            if len(arrays) != 1:
                raise KeyError(str(path) + ' has no ' + key + '; keys=' + ','.join(arrays))
            key = arrays[0]
    array = np.asarray(raw[key])
    if np.iscomplexobj(array):
        array = np.abs(array)
    array = np.squeeze(array)
    if array.ndim != 2:
        raise RuntimeError(path.name + ' ' + key + ' is not a 2-D image.')
    return array.astype(np.float64)


def to_tensor(array, reference=None):
    image = np.asarray(array, dtype=np.float64)
    scale = np.asarray(reference if reference is not None else image, dtype=np.float64)
    low, high = np.percentile(scale, [1, 99])
    if high <= low:
        high = low + 1.0
    image = np.clip((image - low) / (high - low), 0, 1)
    picture = Image.fromarray((image * 255).astype(np.uint8), mode='L')
    original = picture.size
    picture = picture.resize((SIZE, SIZE), Image.BILINEAR)
    values = np.asarray(picture).astype(np.float32) / 255.0
    tensor = torch.from_numpy(values)[None, None].repeat(1, 3, 1, 1)
    return tensor * 2 - 1, original


def png_tensor(path):
    picture = Image.open(path).convert('L')
    original = picture.size
    picture = picture.resize((SIZE, SIZE), Image.BILINEAR)
    values = np.asarray(picture).astype(np.float32) / 255.0
    tensor = torch.from_numpy(values)[None, None].repeat(1, 3, 1, 1)
    return tensor * 2 - 1, original


def crop_support(kernel):
    kernel = np.abs(np.nan_to_num(np.asarray(kernel, dtype=np.float64)))
    kernel = np.squeeze(kernel)
    if kernel.ndim != 2:
        raise RuntimeError('PSF is not 2-D: ' + str(kernel.shape))
    peak = kernel.max()
    if peak <= 0:
        raise RuntimeError('PSF is empty.')
    ys, xs = np.where(kernel >= 0.01 * peak)
    return kernel[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def prepare_kernel(kernel, original_size):
    kernel = crop_support(kernel)
    width, height = original_size
    kernel = zoom(kernel, (SIZE / height, SIZE / width), order=1)
    longest = max(kernel.shape)
    if longest > 81:
        kernel = zoom(kernel, 81 / longest, order=1)
    if min(kernel.shape) < 1:
        raise RuntimeError('PSF vanished while scaling.')
    return kernel


def rf_to_bmode(rf):
    envelope = np.abs(hilbert(rf, axis=0))
    return 20.0 * np.log10(envelope + 1e-6)


def estimate_gaussian(ground_truth, observation):
    truth = ground_truth[0, 0].numpy()
    observed = observation[0, 0].numpy()
    best = None
    for sigma in (0.8, 1.2, 1.8, 2.5, 3.5, 5.0, 7.0):
        radius = max(1, int(round(3 * sigma)))
        axis = np.arange(-radius, radius + 1)
        xx, yy = np.meshgrid(axis, axis)
        kernel = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
        kernel = kernel / kernel.sum()
        predicted = F.conv2d(
            ground_truth[:, :1],
            torch.tensor(kernel, dtype=torch.float32)[None, None],
            padding=radius,
        )[0, 0].numpy()
        error = float(np.mean((predicted - observed) ** 2))
        if best is None or error < best[0]:
            best = (error, kernel, sigma)
    return best[1], best[2], best[0]


def queue(cases, **case):
    case['name'] = case['group'] + '/' + case['folder'] + '/' + case['image']
    cases.append(case)
    print('queued separate image', case['name'], 'source', case['source'], flush=True)
    return cases


def build_cases():
    cases = []
    for index in (1, 2, 3, 4):
        root = DATA / 'simu' / str(index)
        queue(cases, group='simu', folder=str(index), image='rf', source='rf.png',
              legacy=str(index) + '_rf', kind='rf',
              observation=png_tensor(root / 'rf.png'),
              reference=png_tensor(root / 'GT_rf.png'),
              kernel=mat_array(root / 'psf_GT.mat', 'psf_ref'),
              psf_source='psf_GT.mat')
        queue(cases, group='simu', folder=str(index), image='bmode', source='bmode.png',
              legacy=str(index) + '_bmode', kind='bmode',
              observation=png_tensor(root / 'bmode.png'),
              reference=png_tensor(root / 'bmode_GT.png'),
              kernel=mat_array(root / 'psf_est.mat', 'PSF_estim'),
              psf_source='psf_est.mat')
    for index, obs_key, gt_key in ((5, 'us1', 'us1_gt'), (6, 'us', 'us_gt')):
        root = DATA / 'simu' / str(index)
        observed = mat_array(root / 'US_observed.mat', obs_key)
        truth = mat_array(root / 'US_GT.mat', gt_key)
        observation, _ = to_tensor(observed, truth)
        reference, original = to_tensor(truth, truth)
        kernel, sigma, error = estimate_gaussian(reference, observation)
        queue(cases, group='simu', folder=str(index), image='US_observed',
              source='US_observed.mat:' + obs_key, legacy=str(index) + '_us', kind='us',
              observation=(observation, original), reference=(reference, original),
              kernel=kernel, kernel_ready=True,
              psf_source='fitted_gaussian sigma=' + str(sigma) + ' mse=' + str(error))
    kidney = mat_array(DATA / 'simu' / '7' / 'rf_humankidney.mat', 'refl')
    reference, original = to_tensor(kidney, kidney)
    queue(cases, group='simu', folder='7', image='rf_humankidney',
          source='rf_humankidney.mat:refl', legacy='7_kidney', kind='rf',
          observation=None, reference=(reference, original),
          kernel=mat_array(DATA / 'simu' / '7' / 'psf_GT.mat', 'H1'),
          synthesize=True, psf_source='psf_GT.mat')
    vivo = mat_array  # local alias keeps the calls below short
    invivo = DATA / 'vivo' / 'invivo1' / 'data.mat'
    for kind, key in (('bmode', 'bmode'), ('rf', 'rf')):
        image = vivo(invivo, key)
        tensor, original = to_tensor(image)
        queue(cases, group='vivo', folder='invivo1', image=kind, source='data.mat:' + key,
              legacy='invivo1_' + kind, kind=kind,
              observation=(tensor, original), reference=None,
              kernel=vivo(invivo, 'PSF_estim'), psf_source='data.mat:PSF_estim')
    invivo2 = DATA / 'vivo' / 'invivo2'
    tensor, original = png_tensor(invivo2 / 'bmode.png')
    queue(cases, group='vivo', folder='invivo2', image='bmode', source='bmode.png',
          legacy='invivo2_bmode', kind='bmode',
          observation=(tensor, original), reference=None,
          kernel=vivo(invivo2 / 'psf_est.mat', 'cropped_psf'),
          psf_source='psf_est.mat')
    radio = vivo(invivo2 / 'rf.mat', 'matImage')
    tensor, original = to_tensor(radio.astype(np.float64))
    queue(cases, group='vivo', folder='invivo2', image='rf', source='rf.mat:matImage',
          legacy='invivo2_rf', kind='rf',
          observation=(tensor, original), reference=None,
          kernel=vivo(invivo2 / 'psf_est.mat', 'cropped_psf'),
          psf_source='psf_est.mat')
    carotid = DATA / 'vivo' / 'carotid'
    for kind, path, key in (('bmode', carotid / 'bmode.mat', 'img'), ('rf', carotid / 'rf.mat', 'rf')):
        image = vivo(path, key)
        tensor, original = to_tensor(image)
        queue(cases, group='vivo', folder='carotid', image=kind, source=path.name + ':' + key,
              legacy='carotid_' + kind, kind=kind,
              observation=(tensor, original), reference=None,
              kernel_path=carotid / 'psf.mat', psf_source='psf.mat')
    for folder, label in (('carotid_bis', 'carotid_bis'), ('wires_phantom', 'wires')):
        path = DATA / 'vivo' / folder / 'data.mat'
        radio = vivo(path, 'rf_data')
        kernel = vivo(path, 'psf_estimated')
        displays = (
            ('rf', radio, 'data.mat:rf_data'),
            ('bmode', rf_to_bmode(radio), 'envelope of data.mat:rf_data'),
        )
        for kind, image, source in displays:
            tensor, original = to_tensor(image)
            queue(cases, group='vivo', folder=folder, image=kind, source=source,
                  legacy=label + '_' + kind, kind=kind,
                  observation=(tensor, original), reference=None,
                  kernel=kernel, psf_source='data.mat:psf_estimated')
    return cases


def case_dir(case):
    return OUT / case['group'] / case['folder'] / case['image']


def reconstruction_path(case):
    return case_dir(case) / ('reconstruction_' + case['image'] + '.png')


def ground_truth_path(case):
    return case_dir(case) / ('ground_truth_' + case['image'] + '.png')


def observation_path(case):
    return case_dir(case) / ('observation_' + case['image'] + '.png')


def single_picture(path):
    """A usable result is one image, not a side-by-side panel."""
    if not path.is_file() or path.stat().st_size < 1000:
        return False
    with Image.open(path) as picture:
        width, height = picture.size
    return width >= 32 and height >= 32 and width < height * 2 and height < width * 2


def usable(metrics, path):
    if not isinstance(metrics, dict) or 'error' in metrics or not single_picture(path):
        return False
    if 'recon_mse' in metrics:
        mse = float(metrics['recon_mse'])
        if not np.isfinite(mse) or mse > 1.0:
            return False
    for key in ('recon_psnr', 'recon_ssim', 'recon_cnr'):
        if key in metrics and not np.isfinite(float(metrics[key])):
            return False
    return True


def adopt_existing(case):
    """Keep a finished reconstruction of this same image and publish the new name."""
    dest_metrics = case_dir(case) / 'metrics.json'
    dest_recon = reconstruction_path(case)
    if dest_metrics.is_file():
        try:
            existing = json.loads(dest_metrics.read_text())
        except Exception:
            existing = None
        if usable(existing, dest_recon):
            print('separate case', case['name'], 'source', case['source'], 'reuse', dest_recon, flush=True)
            return existing
    legacy = OUT / case['group'] / case['legacy']
    legacy_metrics = legacy / 'metrics.json'
    legacy_recon = legacy / 'reconstruction.png'
    if not legacy_metrics.is_file() or not legacy_recon.is_file():
        print('separate case', case['name'], 'source', case['source'], 'sample', 'no earlier reconstruction', flush=True)
        return None
    try:
        existing = json.loads(legacy_metrics.read_text())
    except Exception:
        existing = None
    if not usable(existing, legacy_recon):
        print('separate case', case['name'], 'source', case['source'], 'sample', 'earlier reconstruction is not usable', flush=True)
        return None
    folder = case_dir(case)
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(legacy_recon, dest_recon)
    legacy_obs = legacy / 'observation.png'
    if legacy_obs.is_file():
        shutil.copyfile(legacy_obs, observation_path(case))
    copied_gt = False
    legacy_gt = legacy / 'ground_truth.png'
    if legacy_gt.is_file() and case['reference'] is not None:
        shutil.copyfile(legacy_gt, ground_truth_path(case))
        copied_gt = True
    existing = dict(existing)
    existing['image'] = case['image']
    existing['source'] = case['source']
    existing['folder'] = case['folder']
    existing['reused_from'] = str(legacy_recon)
    existing['reconstruction_file'] = str(dest_recon)
    if copied_gt:
        existing['ground_truth_file'] = str(ground_truth_path(case))
    dest_metrics.write_text(json.dumps(existing, indent=2) + '\n')
    print('separate case', case['name'], 'source', case['source'], 'reuse', dest_recon, flush=True)
    return existing


def automatic_cnr(tensor):
    image = ((tensor[0, 0] * 0.5) + 0.5).clamp(0, 1).detach().cpu().numpy()
    height, width = image.shape
    center = image[height // 3: 2 * height // 3, width // 3: 2 * width // 3]
    border = np.concatenate([
        image[:height // 8, :].ravel(), image[-height // 8:, :].ravel(),
        image[:, :width // 8].ravel(), image[:, -width // 8:].ravel(),
    ])
    score = abs(center.mean() - border.mean()) / np.sqrt(center.var() + border.var() + 1e-8)
    return float(20.0 * np.log10(score + 1e-8))


def finite_image(tensor):
    """Replace NaN/Inf with 0 and clamp to the model range [-1, 1]."""
    if not torch.is_tensor(tensor):
        return tensor
    tensor = torch.where(torch.isfinite(tensor), tensor, torch.zeros_like(tensor))
    return tensor.clamp(-1, 1)


class FiniteEvaluator:
    """Sanitize images before piq so a NaN sample cannot abort the run."""

    def __init__(self, evaluator):
        self.evaluator = evaluator
        self.main_eval_fn_name = evaluator.main_eval_fn_name

    def __call__(self, gt, measurement, x, reduction='mean'):
        return self.evaluator(
            finite_image(gt), finite_image(measurement), finite_image(x), reduction,
        )


def kernel_for(case):
    if case.get('kernel_ready'):
        return case['kernel']
    if 'kernel_path' in case:
        raw = scipy.io.loadmat(case['kernel_path'])
        arrays = [np.squeeze(value) for key, value in raw.items()
                  if not key.startswith('__') and isinstance(value, np.ndarray)
                  and np.squeeze(value).ndim == 2 and min(np.squeeze(value).shape) > 4]
        kernel = min(arrays, key=lambda value: value.size)
    else:
        kernel = case['kernel']
    observation = case['observation']
    original = observation[1] if observation is not None else case['reference'][1]
    return prepare_kernel(kernel, original)


def run_case(case, model, sampler, evaluator, device):
    reference = None if case['reference'] is None else case['reference'][0].to(device)
    if case.get('synthesize'):
        operator = PSFBlur(kernel_for(case), sigma=0.05)
        reference_cpu = case['reference'][0]
        with torch.no_grad():
            observation = operator(reference_cpu).to(device)
            observation = (observation + 0.05 * torch.randn_like(observation)).clamp(-1, 1)
        reference = reference_cpu.to(device)
    else:
        operator = PSFBlur(kernel_for(case), sigma=0.05)
        observation = case['observation'][0].to(device)
    print('separate case', case['name'], 'source', case['source'], 'sample', 'psf', operator.kernel_shape, case['psf_source'], flush=True)
    torch.manual_seed(42)
    reconstruction = sampler.sample(
        model, sampler.get_start(1, model), operator, observation, evaluator,
        verbose=True, record=False, gt=reference if reference is not None else observation,
    )
    n_bad = int((~torch.isfinite(reconstruction)).sum().item())
    reconstruction = finite_image(reconstruction)
    observation = finite_image(observation)
    if reference is not None:
        reference = finite_image(reference)
    folder = case_dir(case)
    folder.mkdir(parents=True, exist_ok=True)
    row = dict(group=case['group'], folder=case['folder'], image=case['image'], source=case['source'],
               name=case['name'], kind=case['kind'], psf=case['psf_source'],
               kernel_shape='x'.join(str(v) for v in operator.kernel_shape))
    if n_bad:
        row['nonfinite_replaced'] = n_bad
        print('sanitized', n_bad, 'nonfinite values', case['name'], flush=True)
    if reference is not None:
        scores = evaluator(reference, observation, reconstruction)
        baseline = evaluator(reference, observation, observation)
        row.update(recon_psnr=float(scores['psnr']), recon_ssim=float(scores['ssim']),
                   obs_psnr=float(baseline['psnr']), obs_ssim=float(baseline['ssim']),
                   recon_mse=float(torch.mean((((reconstruction * 0.5 + 0.5) - (reference * 0.5 + 0.5)) ** 2))),
                   obs_mse=float(torch.mean((((observation * 0.5 + 0.5) - (reference * 0.5 + 0.5)) ** 2))))
    else:
        row.update(recon_cnr=automatic_cnr(reconstruction), obs_cnr=automatic_cnr(observation))
    # One file per picture. Ground truth is never concatenated with the reconstruction.
    save_image(observation.detach().cpu() * 0.5 + 0.5, observation_path(case))
    save_image(reconstruction.detach().cpu() * 0.5 + 0.5, reconstruction_path(case))
    row['reconstruction_file'] = str(reconstruction_path(case))
    if reference is not None:
        save_image(reference.detach().cpu() * 0.5 + 0.5, ground_truth_path(case))
        row['ground_truth_file'] = str(ground_truth_path(case))
    (folder / 'metrics.json').write_text(json.dumps(row, indent=2) + '\n')
    print(json.dumps(row), flush=True)
    return row


def main():
    device = os.environ.get('DAPS_DEVICE', 'cuda:0')
    np.random.seed(42)
    torch.manual_seed(42)
    if device == 'cpu':
        torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '8')))
    else:
        torch.cuda.set_device(device)
    print('device', device, 'threads', torch.get_num_threads(), flush=True)
    cases = build_cases()
    rows = []
    pending = []
    for case in cases:
        adopted = adopt_existing(case)
        if adopted is None:
            pending.append(case)
            rows.append(None)
        else:
            rows.append(adopted)
    if pending:
        model = get_model(name='ddpm', device=device, model_config={
            'image_size': 256, 'num_channels': 128, 'num_res_blocks': 1, 'channel_mult': '',
            'learn_sigma': True, 'class_cond': False, 'use_checkpoint': False,
            'attention_resolutions': 16, 'num_heads': 4, 'num_head_channels': 64,
            'num_heads_upsample': -1, 'use_scale_shift_norm': True, 'dropout': 0.0,
            'resblock_updown': True, 'use_fp16': False, 'use_new_attention_order': False,
            'model_path': str(DAPS_ROOT / 'checkpoints' / 'ffhq256.pt'),
        })
        sampler = get_sampler(
            latent=False,
            annealing_scheduler_config={'name': 'edm', 'num_steps': 40, 'sigma_max': 100, 'sigma_min': 0.1, 'timestep': 'poly-7'},
            diffusion_scheduler_config={'name': 'edm', 'num_steps': 2, 'sigma_min': 0.01, 'timestep': 'poly-7'},
            mcmc_sampler_config={'num_steps': 40, 'lr': 1e-4, 'tau': 0.01, 'lr_min_ratio': 0.01, 'mc_algo': 'langevin', 'prior_solver': 'gaussian'},
        )
        evaluator = FiniteEvaluator(Evaluator([get_eval_fn('psnr'), get_eval_fn('ssim')]))
        for index, case in enumerate(cases):
            if rows[index] is not None:
                continue
            try:
                rows[index] = run_case(case, model, sampler, evaluator, device)
            except Exception as exc:
                folder = case_dir(case)
                folder.mkdir(parents=True, exist_ok=True)
                row = dict(group=case['group'], folder=case['folder'], image=case['image'],
                           source=case['source'], name=case['name'], kind=case['kind'],
                           psf=case.get('psf_source', ''),
                           error=type(exc).__name__ + ': ' + str(exc))
                (folder / 'metrics.json').write_text(json.dumps(row, indent=2) + '\n')
                print('case failed', case['name'], row['error'], flush=True)
                traceback.print_exc()
                rows[index] = row
    else:
        print('no new samples', flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted(set().union(*(row.keys() for row in rows)))
    with (OUT / 'summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print('wrote', OUT / 'summary.csv', 'cases', len(rows), flush=True)
    if any('error' in row for row in rows):
        raise RuntimeError("One or more cases failed. Inspect summary.csv.")


if __name__ == '__main__':
    main()
