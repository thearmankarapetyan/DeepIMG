# Reproduction guide

[What was measured](methods.md) · [Ultrasound protocol](ultrasound.md) · [Result
tables](../results/README.md)

## Recompute all tables locally

Use Python 3.9 or newer. From a clone of this private repository, run the
following commands at its root.

```bash
python scripts/report.py --write
python -m unittest discover -s tests -v
```

The first command regenerates [results/README.md](../results/README.md) using
the committed CSVs. To redraw the chart, install Matplotlib and run `python
scripts/plot.py`. The [notebook](../notebooks/results.ipynb) explores the same
data. These steps require no weights or private inputs.

## Prepare inference

Use Linux with Git, Bash and a CUDA-capable GPU. Set up each method separately.
On OcciData, use the interactive node for file management and job submission.
Run Python and environment setup inside a compute allocation. Keep data and
caches on project storage.

```bash
python scripts/setup.py ddiff
python scripts/setup.py daps
python scripts/setup.py blinddps
```

Run only the setup commands you need. Each fetches the recorded Git revision
into `vendor/<method>` and applies the team's changes. Setup refuses to
overwrite an existing checkout. The dependency snapshots in
[methods](../methods) describe the Linux environments. CUDA wheels require the
matching PyTorch index. Use a separate environment for each method.

| Method | Python | PyTorch / torchvision | Wheel index |
| --- | --- | --- | --- |
| DDiff | 3.12 | 2.7.1 / 0.22.1 | cu118 |
| DAPS | 3.8 | 2.3.0 / 0.18.0 | cu121 |
| BlindDPS | 3.8 | 1.11.0 / 0.12.0 | cu113 |

Example setup with Conda, run one block at a time. The older environments
reproduce legacy dependencies. Keep them isolated. The snapshots are records of
the original machines and may include platform-specific packages.

```bash
conda create -y -n deepimg-ddiff python=3.12
conda activate deepimg-ddiff
python -m pip install torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r vendor/ddiff/requirements.txt pooch tifffile \
  opencv-python-headless lmdb tensorboard ninja
(cd vendor/ddiff && bash download.sh)
```

```bash
conda create -y -n deepimg-daps python=3.8
conda activate deepimg-daps
python -m pip install torch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 \
  --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r vendor/daps/requirements.txt
mkdir -p vendor/daps/checkpoints vendor/daps/dataset
```

Use the FFHQ and ImageNet DDPM, nonlinear blur and test dataset sections of
[DAPS
download.sh](https://github.com/zhangbingliang2019/DAPS/blob/0b182726f84df1ad26fde4dccebefda4747b82d8/download.sh)
from inside `vendor/daps`. The full script also downloads unused latent models.
If you already ran DDiff's download script, the two methods use the same public
weights and data. Reuse them in a fresh DAPS checkout as follows.

```bash
ln -s ../../ddiff/models/ffhq_10m.pt vendor/daps/checkpoints/ffhq256.pt
ln -s ../../ddiff/models/imagenet256.pt vendor/daps/checkpoints/imagenet256.pt
ln -s ../../ddiff/datasets/test-ffhq vendor/daps/dataset/test-ffhq
ln -s ../../ddiff/datasets/test-imagenet vendor/daps/dataset/test-imagenet
mkdir -p vendor/daps/forward_operator/bkse/experiments/pretrained
ln -s "$PWD/vendor/ddiff/bkse/experiments/pretrained/GOPRO_wVAE.pth" \
  vendor/daps/forward_operator/bkse/experiments/pretrained/GOPRO_wVAE.pth
```

```bash
conda create -y -n deepimg-blind python=3.8
conda activate deepimg-blind
python -m pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 \
  --extra-index-url https://download.pytorch.org/whl/cu113
python -m pip install -r vendor/blinddps/requirements.txt \
  lpips==0.1.4 scikit-image==0.21.0
mkdir -p vendor/blinddps/models
```

Obtain the [BlindDPS
checkpoints](https://github.com/BlindDPS/blind-dps#2-download-pretrained-checkpoint)
and place `ffhq_10m.pt`, `kernel_checkpoint.pt` and `tilt_checkpoint.pt` in that
models directory. The upstream demo contains three example PNGs. For a 100-image
evaluation, point the task YAML's data root to a separate directory with exactly
100 authorized FFHQ PNGs at 256 × 256. The original Colab subset and metric
notebook remain unavailable.

## Run natural-image experiments

Activate the corresponding environment before each command. Use `--dry-run` to
inspect the command without running the model. Omit `--limit 1` to run 100
inputs. BlindDPS uses the whole configured folder.

```bash
conda activate deepimg-ddiff
python scripts/run.py ddiff imagenet inpaint_box --limit 1
conda activate deepimg-daps
python scripts/run.py daps ffhq downsample --limit 1
conda activate deepimg-blind
python scripts/run.py blinddps ffhq motion_deblur
```

DDiff and DAPS accept `ffhq` or `imagenet` and the task keys `deconv`,
`downsample`, `inpaint_box`, `inpaint_random`, `motion_deblur`,
`nonlinear_blur`, `phase_retrieval` and `hdr`. BlindDPS supports
`motion_deblur`, `gaussian_deblur` and `turbulence`. The turbulence entry is a
demo. Outputs go to `runs/<method>/<dataset>/<task>`. Move an earlier output
directory before repeating a task. DDiff starts a process per image. The two
guarded HDR retries deliberately run on CPU. DAPS uses seed 42. DDiff generally
preserves upstream stochastic behavior.

For SLURM, activate the environment and submit from the repository root. Set the
partition, account and time to match the allocation. For example, a single DAPS
input can be submitted with `sbatch scripts/gpu.sbatch scripts/run.py daps ffhq
deconv --limit 1`. Increase the requested time for full runs.

## Ultrasound and follow-up experiments

Provide the authorized, extracted dataset in `data/US_data` or set `US_DATA` to
the directory containing `simu/1` through `simu/7` and `vivo/`. The [case
loader](../experiments/ultrasound/run_all.py) lists the expected PNG and MAT
keys. All 21 cases are read during preparation, including the private
acquisitions. The DDiff preparation step imports the DAPS loader and must run in
the DAPS environment.

```bash
conda activate deepimg-daps
python experiments/ultrasound/run_all.py
python experiments/ultrasound/prepare.py
conda activate deepimg-ddiff
for i in {0..28}; do
  python experiments/ultrasound/evaluate.py "$i" || break
done
python experiments/ultrasound/collect.py
```

DDiff indices 0–20 use the project PSFs. Indices 21–28 apply the eight paper
tasks to the 11 references. The collectors write under `runs/ultrasound/`. The
archived DAPS ultrasound job requested CPU. Set `DAPS_DEVICE=cpu` for that path.
The portable runner defaults to GPU. Move existing results before changing
inputs, weights or settings because completed cases are reused.

For training, place extracted CAMUS sequences and split files under
`runs/finetune/data/CAMUS/`. For the mixed-data run add
`runs/finetune/data/medical/busi/` and `runs/finetune/data/medical/fetal/` with
the official fetal split CSV. Use only datasets you have permission to process.

```bash
conda activate deepimg-daps
python -m pip install nibabel
python experiments/finetune/finetune_us.py
export DAPS_MODEL="$PWD/runs/finetune/checkpoints/ffhq256_us_v4.pt"
python experiments/finetune/evaluate_simu.py
```

The CAMUS-only alternative uses `finetune_camus.py` and `ffhq256_camus.pt`.
Evaluation reads the project dataset and restricts scoring to simulated cases.
Training writes checkpoints, logs and previews under `runs/finetune/`. The
attention pilot is independent and runs with `bash experiments/attention/run.sh`
in the DAPS environment with its FFHQ inputs.

## Sharing changes

Keep vendor checkouts, raw images, model files, job logs and inference outputs
outside commits. For new experiments, record the revision, data split, device,
seeds, metric conventions and sample selection. Review notebook outputs before
committing. The committed tables summarize existing runs. The tests check the
exports and command assembly, without downloading weights or performing a new
training run.
