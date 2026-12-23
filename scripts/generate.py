import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import glob
from safetensors.torch import load
import torch
import numpy as np
from scipy.spatial.transform import Rotation as R
from easydict import EasyDict
import yaml
from transformers.utils import logging
import plotly.graph_objects as go
from tqdm import tqdm
import pickle
import plotly.graph_objects as go
from data_utils.utils import hh_normalize
import pickle
from natsort import natsorted

from models.model_factory import get_model
from utils.parsing import get_args_from_config
from data_utils.data_module import DataModule
import pymotion.rotations.dual_quat_torch as dquat
from data_utils.utils import align_rotation, get_world_pos_from_dual_quat
from models.losses import *
from utils.constants import data_path, CKPT_ROOT

torch.manual_seed(42)
torch.set_printoptions(sci_mode=False)
logging.set_verbosity_info()
logger = logging.get_logger(__name__)


def load_cfg(ckpt_path):
    cfg_path = f'{ckpt_path}/config.yaml'
    cfg = EasyDict({'cfg_file': cfg_path, 'output_dir': ''})
    _, model_args, data_args = get_args_from_config(cfg)
    return model_args, data_args


def load_model(model_args, data_args):
    model = get_model(model_args=model_args, data_args=data_args).eval().cuda()
    return model


def load_ckpt(model, ckpt_path):
    with open(ckpt_path, "rb") as f:
        data = f.read()
    state_dict = load(data)
    ret = model.load_state_dict(state_dict, strict=False)
    if len(ret.missing_keys) > 0:
        logger.info('Missing Keys:')
        for mk in ret.missing_keys:
            logger.info(mk)
        logger.info('\nINGNORING!')
    else:
        logger.info('All keys loaded successfully')


def get_dataset(data_args, mode='eval'):
    data_args[data_args.dataset_name]['transforms'] = {}
    ds_module = DataModule(data_args, logger=logger, load_cached=True)
    if mode == 'eval':
        dataset = ds_module.eval_dataset
    elif mode == 'train':
        dataset = ds_module.train_dataset
    logger.info(f'\nLoaded {dataset.dataset_name} ({mode} split)')
    return dataset


def fetch_data(dataset, limit=None):
    gt = []
    xs = []
    for sample in tqdm(dataset):
        if len(sample) == 3:
            x, labels, o = sample.values()
        else:
            x, labels = sample.values()
            o = None
        x = x.cuda()
        xs.append(x)
        labels = {k: v.cuda() for k, v in labels.items()}
        gt.append(labels['target_pos'].squeeze())
        if len(gt) == limit:
            break
    xs = torch.cat(xs, 0)
    gt = torch.cat(gt, 0)
    return xs, gt


def load_session_data(dir_path,
                      dataset='TotalCapture',
                      joint_info=None,
                      include_gmv=True,
                      hh_norm=True,
                      xy_align=False,
                      swap_yz=False,
                      sparse_predict=False,
                      refs=True,
                      ref_points=None,
                      pattern='*.npy',
                      use_knees=False):
    poses = []
    xs = []
    pwds = []
    global_movement = []
    norm_scale_factors = []
    print(f'>>>>>>> knees: {use_knees}')

    for y_p in tqdm(natsorted(glob.glob(f'{dir_path}/{pattern}'))):
        motion_session = torch.from_numpy(np.load(y_p))
        trans = motion_session[:, joint_info.joint_map['Pelvis']:joint_info.joint_map['Pelvis']+1]
        if hh_norm:
            motion_session, scale_factor = hh_normalize(motion_session, head_idx=joint_info.joint_map['Head'], hips_idx=joint_info.joint_map['Pelvis'])
            norm_scale_factors.append((y_p, scale_factor))

        motion_session = motion_session - trans
        if include_gmv:
            motion_session += trans

        if refs:
            motion_session = torch.cat([motion_session, torch.tensor(ref_points).expand(motion_session.shape[0], -1, -1)], 1).cuda()
        if use_knees:
            joint_info.sparse_joints = joint_info.sparse_joints_knees

        sparse_joints = motion_session[:, joint_info.sparse_joints + list(range(-len(ref_points), 0))]
        xs.append(torch.cdist(sparse_joints, sparse_joints, p=2))
        poses.append(motion_session)
    return xs, poses, norm_scale_factors


def load_session_data_uipdb(dir_path=data_path('UIP-DB', 'test'),
                            joint_info=None,
                            ref_points=None,
                            hh_norm=True,
                            xy_align=False,
                            swap_xy=False,
                            sparse_predict=False,
                            refs=True,
                            use_knees=True):
    if use_knees:
        joint_info.sparse_joints = joint_info.sparse_joints_knees
    joint_idx = joint_info.sparse_joints if sparse_predict else list(range(24))
    xs = []
    gt = []
    npys = natsorted(glob.glob(f'{dir_path}/JOINTS_NPY/*.npy'))
    uwbs = natsorted(glob.glob(f'{dir_path}/VUWB_NPY/*.npy'))
    num_sessions = len(npys)
    norm_scale_factors = []
    for s_id in range(num_sessions):
        gp = npys[s_id]
        uwbp = uwbs[s_id]
        tensor = torch.from_numpy(np.load(gp)).float()#[..., [0,2,1]] # -> swap y and z axes
        uwb = torch.from_numpy(np.load(uwbp)).float().cuda()
        # reorder:
        # tensor = tensor[:, [0, 2, 1, 3, 5, 4, 6, 8, 7, 9, 11, 10, 12, 14, 13, 15, 17, 16, 19, 18, 21, 20, 23, 22]]
        uwb = uwb[:, [5, 4, 1, 0, 3, 2]][..., [5, 4, 1, 0, 3, 2]]
        if swap_xy:
            tensor = tensor[..., [1,0,2]]
            tensor[... ,1] *= -1
        if xy_align:
            tensor[..., -1] -= tensor[..., -1].min()
        if hh_norm:
            tensor_n, scale_factor = hh_normalize(tensor, **joint_info.hh_idx)
            norm_scale_factors.append((s_id, scale_factor))
            # uwb
        if sparse_predict:
            tensor = tensor[:, joint_idx]
        tensor_n = tensor_n[:, joint_info.sparse_joints]
        if refs:
            tensor = torch.cat([tensor, torch.tensor(ref_points).expand(tensor.shape[0], -1, -1)], 1).cuda()
            tensor_n = torch.cat([tensor_n, torch.tensor(ref_points).expand(tensor_n.shape[0], -1, -1)], 1).cuda()
        gt.append(tensor)
        pwd = torch.cdist(tensor_n, tensor_n, p=2)
        s1 = scale_factor
        s2 = uwb[:,0,1].mean()
        uwb = (uwb / (uwb[0] / pwd[0, :-3, :-3])).nan_to_num(0)
        pwd[:, :-3, :-3] = uwb
        xs.append(pwd)
    return xs, gt, norm_scale_factors


def save(pred, target_dir, fn):
    os.makedirs(target_dir, exist_ok=True)
    np.save(f'{target_dir}/{fn}', pred.cpu().detach().numpy())
    logger.info(f'dumped {fn} at {target_dir} (tensor shape: {tuple(pred.shape)})')


# evaluation sets: name -> (folder of ground-truth joints under WIP_DATA_ROOT, file pattern).
# NOTE: TotalCapture/JOINTS_NPY may also contain other .npy files, hence the name filter.
GT_DIRS = {
    'TotalCapture': (data_path('TotalCapture', 'JOINTS_NPY'), '*TotalCapture*.npy'),
    'DanceDB_AMASS': (data_path('DanceDB_AMASS', 'JOINTS_NPY'), '*.npy'),
    'DIP_IMU': (data_path('DIP_IMU', 'JOINTS_NPY'), '*.npy'),
}


def find_ckpt(expt_dir, ckpt=None):
    """`ckpt` = checkpoint folder name (e.g. checkpoint-94000); default: the latest one in expt_dir."""
    if ckpt is None:
        ckpts = natsorted(c for c in os.listdir(expt_dir) if c.startswith('checkpoint'))
        assert len(ckpts) > 0, f'no checkpoint-* folder found in {expt_dir}'
        ckpt = ckpts[-1]
    return os.path.join(expt_dir, ckpt, 'model.safetensors')


if __name__ == '__main__':
    import argparse
    from data_utils import amass_joints

    parser = argparse.ArgumentParser(description='Run a trained WiP model on test sequences and dump predicted joints (.npy)')
    parser.add_argument('--expt_dir', required=True,
                        help='folder with config.yaml and checkpoint-*/ (relative paths are resolved against WIP_CKPT_ROOT)')
    parser.add_argument('--ckpt', default=None, help='checkpoint folder name, default: latest')
    parser.add_argument('--datasets', nargs='+', default=['TotalCapture'], choices=list(GT_DIRS))
    parser.add_argument('--add_noise', action='store_true')
    args = parser.parse_args()

    expt_dir = args.expt_dir if os.path.isabs(args.expt_dir) or os.path.isdir(args.expt_dir) \
        else os.path.join(CKPT_ROOT, args.expt_dir)
    print(f'Experiment directory: {expt_dir}')
    ckpt_path = find_ckpt(expt_dir, args.ckpt)

    cfg = load_cfg(expt_dir)
    model = load_model(*cfg)
    load_ckpt(model, ckpt_path)
    refs = model.data_args.refs
    # models trained with knee markers instead of feet (UIP-DB setting) say so in their data config
    use_knees = bool(getattr(model.data_args, 'use_knees', False))
    print(f'Sparse joints: {"knees" if use_knees else "feet"}')

    for dataset in args.datasets:
        GT_DIR, pattern = GT_DIRS[dataset]
        target_dir = f'{expt_dir}/{dataset}'
        xs, gt, norm_scales = load_session_data(GT_DIR, joint_info=amass_joints, ref_points=refs, pattern=pattern, use_knees=use_knees)
        fns = [os.path.basename(p) for p in natsorted(glob.glob(f'{GT_DIR}/{pattern}'))]
        for i, x in tqdm(enumerate(xs), total=len(xs)):
            pred, _, _ = model.generate(x.unsqueeze(0), y=None, init_pose=None, add_noise=args.add_noise, noise_params={})
            pred /= norm_scales[i][1]
            save(pred=pred[:, :-len(refs)], target_dir=target_dir, fn=fns[i])
            logger.info(f'Saved session #{fns[i]}({i})')

        # save per-session normalization factors
        with open(f'{os.path.dirname(ckpt_path)}/hh_scales_{dataset}.pkl', 'wb') as f:
            pickle.dump(norm_scales, f)
