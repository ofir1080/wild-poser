# Towards Mocap Anywhere: Pairwise-Distance based Motion Capture in the Wild (for the Wild)

Official repository for the paper **Towards Mocap Anywhere: Pairwise-Distance based Motion Capture in the Wild (for the Wild)**
by Ofir Abramovich, Ariel Shamir and Andreas Aristidou.

[![arXiv](https://img.shields.io/badge/arXiv-2601.19519-b31b1b.svg)](https://arxiv.org/abs/2601.19519) [![PDF](https://img.shields.io/badge/PDF-Download-blue.svg)](https://arxiv.org/pdf/2601.19519) [![Project Page](https://img.shields.io/badge/Project-Page-green.svg)](https://ofir1080.github.io/wild-poser/)

We reconstruct full-body 3D motion from sparse pairwise-distance (UWB) measurements between body-mounted sensors. Our model, **Wild-Poser** (WiP), is a compact, real-time Transformer that predicts 3D joint positions from noisy PWD measurements and generalizes across humans and non-human species without per-subject body measurements or shape fitting.

## Repository structure

```
assets/          figures
checkpoints/     pretrained checkpoints (not tracked by git)
data/            datasets (not tracked; location set by WIP_DATA_ROOT)
datasets/        arrow datasets built by scripts/dataset_load_save.py (not tracked)
data_utils/      dataset extraction / preprocessing
docs/            project page (index.html + assets)
engine/          training engine
experiments/     training outputs (not tracked; location set by WIP_EXPT_ROOT)
example_expts/   example training configs
models/          WiP model code
scripts/         training / generation / evaluation scripts
utils/           shared utilities and constants
environment.yml
requirements.txt
LICENSE
```

## Installation

The code base was trained and tested with Python 3.12, PyTorch 2.2.2 (CUDA 12.1) and Transformers 4.44.0.

```sh
git clone git@github.com:ofir1080/wild-poser.git
cd wild-poser
conda env create -f environment.yml
conda activate wip
```

(or, in an existing Python 3.12 env: `pip install -r requirements.txt`)

Run all commands below from the repository root.

### Paths
Nothing is hard-coded; locations are controlled by three optional environment variables (see `utils/constants.py`):

| Variable | Default | Content |
|---|---|---|
| `WIP_DATA_ROOT` | `./data` | datasets (layout below) |
| `WIP_EXPT_ROOT` | `./experiments` | training outputs (config copy, checkpoints, logs) |
| `WIP_CKPT_ROOT` | `./checkpoints` | pretrained checkpoints used by `generate.py` |

Expected layout of `WIP_DATA_ROOT`:
```
AMASS/processed/*.npy               # output of data_utils/extract_preprocess_amass.py
TotalCapture/JOINTS_NPY/*.npy       # ground-truth joints, for generate.py / evaluate.py
DanceDB_AMASS/JOINTS_NPY/*.npy
DIP_IMU/JOINTS_NPY/*.npy
UIP-DB/test/JOINTS_NPY/*.npy
```

### WiP models
- *Human-WiP*: trained to reconstruct the full-body human skeleton (24 joints, following AMASS and SMPL), in two sensor configurations (rows of the table below):
  - *WiP (feet)*: sparse input from the feet sensor set (default).
  - *WiP (knees)*: sparse input from the knee sensor set (`use_knees: true` in the config; detected automatically by `generate.py`).
- *SI-WiP*: trained without human priors, used for wildlife. See paper for more details. (Checkpoints: TBA.)

Each model is trained in two stages: Stage I (from scratch) and Stage II (fine-tuning with inter-attention on top of a Stage I checkpoint, for noisy input).

**Pretrained checkpoints:** (links coming soon)

| Model         | Stage I      | Stage II     |
|---------------|--------------|--------------|
| WiP (feet)    | TBA          | TBA          |
| WiP (knees)   | TBA          | N/A          |

Place each checkpoint folder (it contains `config.yaml` and `checkpoint-*/model.safetensors`) under `WIP_CKPT_ROOT`.
The Stage II config (`example_expts/train_wip_sii.yaml`) initializes from a Stage I checkpoint through `pt_ckpt:`
(currently `checkpoints/wip_i/checkpoint-94000`) - edit that path to point to yours.

### Datasets

Training:
- [AMASS](https://amass.is.tue.mpg.de/) (w\o TotalCapture in our setting)

Evaluation:
- [TotalCapture](https://cvssp.org/data/totalcapture/) (from AMASS)
- [DanceDB](https://dancedb.cs.ucy.ac.cy/) (from AMASS)
- [DIP-IMU](https://dip.is.tue.mpg.de/download.php)

#### Processing the AMASS dataset
1. Download the AMASS `*.tar.bz2` archives into one folder (e.g. `$WIP_DATA_ROOT/AMASS`) and download the SMPL model
   (`basicModel_f_lbs_10_207_0_v1.0.0.pkl`, from [SMPL](https://smpl.is.tue.mpg.de/)).
2. Extract and convert to global joint positions:
   ```sh
   AMASS_DIR=$WIP_DATA_ROOT/AMASS SMPL_MODEL_PATH=/path/to/basicModel_f_lbs_10_207_0_v1.0.0.pkl \
       python data_utils/extract_preprocess_amass.py
   ```
   This writes `<AMASS_DIR>/processed/*.npy`.
3. Build the arrow datasets (saved to `./datasets`), choosing the data split:
   ```sh
   python scripts/dataset_load_save.py --split data_utils/amass_no_tt.yaml   # or amass_no_ddb.yaml
   ```
   Training reads the arrow datasets from `./datasets`, so run training from the repository root.

## Usage

#### Training WiP model
To train WiP from scratch (Stage I), execute the following:
```sh
export DEBUG_MODE=True   # disables Weights and Biases
python scripts/train_from_config.py -cfg=example_expts/train_wip_si.yaml -od=./<dest_dir>
```
Stage II (fine-tuning with inter-attention on top of a Stage I checkpoint) uses `example_expts/train_wip_sii.yaml`.

*Note: multi-GPU experiments were executed with `scripts/train.sh` (`CUDA_VISIBLE_DEVICES=0,1 bash scripts/train.sh <config.yaml>`), which launches `torch.distributed.run` (i.e. `torchrun`). Feel free to modify it.*

#### Evaluating WiP model
- First, run `generate.py` to produce NPY results for the desired test sets. It reads `config.yaml` and the latest
  `checkpoint-*` of the experiment folder (use `--ckpt checkpoint-<step>` to choose another), and writes the
  predictions to `<expt_dir>/<dataset>/`. A relative `--expt_dir` is resolved under `WIP_CKPT_ROOT`:
  ```sh
  python scripts/generate.py --expt_dir wip_sii --datasets TotalCapture DIP_IMU   # add --add_noise for noisy input
  ```
- Then run `evaluate.py` to produce the numeric evaluations reported in the paper:
  ```sh
  python scripts/evaluate.py --exp_dir checkpoints/wip_sii --datasets TotalCapture --metrics pos
  ```
  `evaluate.py` uses the `articulate` package from the PIP project (Yi et al., "Physical Inertial Poser"), which
  must be on your `PYTHONPATH`, and an SMPL model file (`SMPL_MODEL_PATH`, default `basicmodel_m_lbs_10_207_0_v1.0.0.pkl`).
  `--metrics ang` (SIP / vertex error) additionally needs SMPL-fitted results (`SMPL_results_*/` folders).

## Visualizing results
Visualizations were produced with [Blender's Python API](https://docs.blender.org/api/current/info_quickstart.html). Please contact us for more info.
![wip_vis.gif](assets/wip_vis.gif)

## Project page

The page lives in [docs/](docs/). To preview it locally, run `python3 -m http.server` inside `docs/` and open http://localhost:8000.

## Citation

```bibtex
@article{abramovich2026mocap,
  title={Towards Mocap Anywhere: Pairwise-Distance based Motion Capture in the Wild (for the Wild)},
  author={Abramovich, Ofir and Shamir, Ariel and Aristidou, Andreas},
  journal={arXiv preprint arXiv:2601.19519},
  year={2026}
}
```

## Credits & license

The project page is built on the [Clarity template](https://shikun.io/projects/clarity) by Shikun Liu, licensed under CC BY-SA 4.0 (see [docs/LICENSE](docs/LICENSE)). Icons: [Font Awesome Free](docs/assets/vendor/fontawesome/LICENSE.txt).

This code is distributed under an [MIT LICENSE](LICENSE).

## Acknowledgements

- Evaluation scripts were borrowed from the "Physical Inertial Poser" project (by Yi et al.)
- The model codebase was built on top of [HuggingFace T5](https://github.com/huggingface/transformers/blob/main/src/transformers/models/t5/modeling_tf_t5.py) (under Transformers)
