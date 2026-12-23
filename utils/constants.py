"""Central place for filesystem locations.

Every path can be overridden with an environment variable, so nothing in the
code base needs editing to run on a new machine:

    WIP_DATA_ROOT   raw / processed datasets            (default: <repo>/data)
    WIP_EXPT_ROOT   training outputs (checkpoints, logs) (default: <repo>/experiments)
    WIP_CKPT_ROOT   pretrained checkpoints               (default: <repo>/checkpoints)

Expected layout under WIP_DATA_ROOT:

    AMASS/processed/*.npy                 (output of data_utils/extract_preprocess_amass.py)
    TotalCapture/JOINTS_NPY/*.npy         (evaluation ground truth)
    DanceDB_AMASS/JOINTS_NPY/*.npy
    DIP_IMU/JOINTS_NPY/*.npy
    UIP-DB/test/JOINTS_NPY/*.npy
    MA-DB/synced/                         (optional, wildlife / MA-DB)
    Nymeria/processed/                    (optional)
"""
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_ROOT = os.environ.get('WIP_DATA_ROOT', os.path.join(REPO_ROOT, 'data'))
EXPT_ROOT_OUTDIR = os.environ.get('WIP_EXPT_ROOT', os.path.join(REPO_ROOT, 'experiments'))
CKPT_ROOT = os.environ.get('WIP_CKPT_ROOT', os.path.join(REPO_ROOT, 'checkpoints'))


def data_path(*parts):
    """Path inside WIP_DATA_ROOT."""
    return os.path.join(DATA_ROOT, *parts)
