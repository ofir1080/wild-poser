import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from torch import nn
import numpy as np
from prettytable import PrettyTable
import glob
from natsort import natsorted
from data_utils import amass_joints, madb_joints
import os
from data_utils.utils import hh_normalize
from utils.constants import data_path

try:
    # `articulate` is the helper package of the PIP project (Yi et al., "Physical Inertial Poser", CVPR 2022);
    # get it from the PIP code release and put the folder that contains `articulate/` on PYTHONPATH.
    from articulate.math import angle_between, radian_to_degree, quaternion_to_rotation_matrix, quaternion_to_axis_angle, axis_angle_to_rotation_matrix
    from articulate.model import ParametricModel
except ImportError as e:
    raise ImportError("evaluate.py needs the `articulate` package from the PIP project on PYTHONPATH "
                      "(see README, 'Evaluating WiP model').") from e

# SMPL model used for the angular / vertex metrics (download from https://smpl.is.tue.mpg.de/)
SMPL_MODEL_PATH = os.environ.get('SMPL_MODEL_PATH', 'basicmodel_m_lbs_10_207_0_v1.0.0.pkl')



class MotionEvaluator(nn.Module):
    names = [
        'Joint Position Error (cm)',
        'EF Position Error (cm)',
        'Relative Jitter Error (km/s^3)',
        # 'Jitter Error (km/s^3)',
        'True Jitter Error (km/s^3)',
        'Translation Error (cm)',
        # 'Masked Joint Position Error (cm)',
        'Skeletal Geometry Error (cm)',
        ]

    names_ang = [
        'SIP Error (deg)',
        'Vertex Error (cm)',
        ]

    r"""
    Evaluator for full motions (pose sequences with global translations). Plenty of metrics.
    """
    def __init__(self, align_joint=0, fps=60):
        r"""
        Init a full motion evaluator.

        :param official_model_file: Path to the official SMPL/MANO/SMPLH model to be loaded.
        :param align_joint: Which joint to align. (e.g. SMPLJoint.ROOT). By default the root.
        :param rep: The rotation representation used in the input poses.
        :param use_pose_blendshape: Whether to use pose blendshape or not.
        :param joint_mask: If not None, local angle error, global angle error, and joint position error
                           for these joints will be calculated additionally.
        :param fps: Motion fps, by default 60.
        :param device: torch.device, cpu or cuda.
        """

        super().__init__()
        self.model = ParametricModel(official_model_file=SMPL_MODEL_PATH, device='cuda')
        self.align_joint = align_joint
        self.fps = fps
        self.ignored_joint_mask = [0, 7, 8, 10, 11, 20, 21, 22, 23]
        self.reduced_joint_mask = [1, 2, 3, 4, 5, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19]
        self.ef_joint_mask = amass_joints.sparse_joints[1:]
        self.ef_joint_mask_knees = amass_joints.sparse_joints_knees[1:]
        self.sip_joints = [1, 2, 16, 17]
    
    def m_pwd(self, M):
        return torch.cdist(M, M, p=2)

    def forward(self, joint_p, joint_t):
        r"""
        Get the measured errors. The returned tensor in shape [10, 2] contains mean and std of:
        --  0.  Joint position error (align_joint position aligned).                                                    je
        --  4.  Predicted motion jerk (with global translation).                                                        jkp
        --  5.  True motion jerk (with global translation).                                                             jkt
        --  6.  Translation error (mean root translation error per second, using a time window size of 1s).             te
        --  7.  Masked joint position error (align_joint position aligned, zero if mask is None).                       mje
        
        not relevant for now:
        # --  1.  Vertex position error (align_joint position aligned).                                                   ve
        # --  2.  Joint local angle error (in degrees).                                                                   lae
        # --  3.  Joint global angle error (in degrees).                                                                  gae
        # --  8.  Masked joint local angle error. (in degrees, zero if mask is None).                                     mlae
        # --  9.  Masked joint global angle error. (in degrees, zero if mask is None).                                    mgae
        # --  10. Tracking error. Mean joint error of the whole motions (including global translation and rotation).

        :param pose_p: Predicted pose or the first pose in shape [batch_size, *] that can
                       reshape to [batch_size, num_joint, rep_dim].
        :param pose_t: True pose or the second pose in shape [batch_size, *] that can
                       reshape to [batch_size, num_joint, rep_dim].
        :param shape_p: Predicted shape that can expand to [batch_size, 10]. Use None for the mean(zero) shape.
        :param shape_t: True shape that can expand to [batch_size, 10]. Use None for the mean(zero) shape.
        :param tran_p: Predicted translations in shape [batch_size, 3]. Use None for zeros.
        :param tran_t: True translations in shape [batch_size, 3]. Use None for zeros.
        :return: Tensor in shape [10, 2] for the mean and std of all errors.
        """
        f = self.fps
        offset_from_p_to_t = (joint_t[:, self.align_joint] - joint_p[:, self.align_joint]).unsqueeze(1)
        tre = (joint_p - joint_t).norm(dim=2)                         # N, J
        je_all = (joint_p + offset_from_p_to_t - joint_t).norm(dim=2)     # N, J
        je = je_all[:, self.reduced_joint_mask]
        jkp = ((joint_p[3:] - 3 * joint_p[2:-1] + 3 * joint_p[1:-2] - joint_p[:-3]) * (f ** 3)).norm(dim=2)   # N, J
        jkt = ((joint_t[3:] - 3 * joint_t[2:-1] + 3 * joint_t[1:-2] - joint_t[:-3]) * (f ** 3)).norm(dim=2)   # N, J
        rej = (jkp - jkt).abs()
        te = ((joint_p[f:, :1] - joint_p[:-f, :1]) - (joint_t[f:, :1] - joint_t[:-f, :1])).norm(dim=2)        # N, 1
        if torch.isnan(te.mean()).item():
            print()
        efje = je_all[:, self.ef_joint_mask]
        sge = (self.m_pwd(joint_p) - self.m_pwd(joint_t)).abs().mean() # 
        res = self.aggregate_results([
            torch.tensor([je.mean(), je.std(dim=0).mean()]),
            torch.tensor([efje.mean(), efje.std(dim=0).mean()]),
            torch.tensor([jkt.mean(), jkt.std(dim=0).mean()]),
            torch.tensor([rej.mean(), jkt.std(dim=0).mean()]),
            torch.tensor([te.mean(), te.std(dim=0).mean()]),
            None,
            None,
            torch.tensor([sge.mean(), sge.std(dim=0).mean()]),
            ])
        return res
    
    def forward_ang(self, pose_p, pose_t):
        pose_p[:, self.ignored_joint_mask] = torch.eye(3, device=pose_p.device)
        pose_t[:, self.ignored_joint_mask] = torch.eye(3, device=pose_t.device)
        pose_local_p = pose_p.flatten(-3, -1)
        pose_local_t = pose_t.flatten(-3, -1)
        pose_global_p, joint_p, vertex_p = self.model.forward_kinematics(pose_local_p, calc_mesh=True)
        pose_global_t, joint_t, vertex_t = self.model.forward_kinematics(pose_local_t, calc_mesh=True)
        
        offset_from_p_to_t = (joint_t[:, self.align_joint] - joint_p[:, self.align_joint]).unsqueeze(1)
        ve = (vertex_p + offset_from_p_to_t - vertex_t).norm(dim=2)
        gae = radian_to_degree(angle_between(pose_global_p, pose_global_t).view(pose_p.shape[0], -1))         # N, J
        sip = gae[:, self.sip_joints]
        ang_res = {n: torch.tensor([v.mean(), v.std(dim=0).mean()]) for n, v in zip(self.names_ang, [sip, ve*100])}
        print(ang_res)
        return ang_res

    def _preprocess(self, pose, shape=None, tran=None):
        shape = shape.to(self.device) if shape is not None else shape
        tran = tran.to(self.device) if tran is not None else tran
        return pose, shape, tran

    def aggregate_results(self, errs):
        je, efje, jkt, rej, te, mje, tre, sge = errs
        je *= 100
        efje *= 100
        jkt /= 1000
        rej /= 1000
        te *= 100
        # tre /= 100
        sge *= 100
        return {n: v for n, v in zip(self.names, [je, efje, rej, jkt, te, sge])}

def print_eval_result(eval_dicts: list, filter_keys: set = {}, model_names: str = ''):
    header = ['Metric'] + model_names
    tab = PrettyTable(header)
    key_list = [key for key in eval_dicts[0].keys() if key not in filter_keys]
    for key in key_list:
        row = [key]
        for d in eval_dicts:
            mean_std = d[key]
            if isinstance(mean_std[0], list):
                for m_ms in mean_std:
                    row += [f'{m_ms[0]:.3f}'] # + '    ' + f'{m_ms[1]:.3f}']
            else:
                row += [f'{mean_std[0]:.3f}'] # + '    ' + f'{mean_std[1]:.3f}']
        tab.add_row(row)
    print(tab)
    return tab


# dataset -> (predictions sub-folder written by generate.py, ground-truth JOINTS_NPY folder, GT file pattern)
# (TotalCapture/JOINTS_NPY also holds other .npy files, hence the name filter)
POS_SOURCES = {
    'TotalCapture': ('TotalCapture', data_path('TotalCapture', 'JOINTS_NPY'), '*TotalCapture*.npy'),
    'DanceDB': ('DanceDB_AMASS', data_path('DanceDB_AMASS', 'JOINTS_NPY'), '*.npy'),
    'DIP-IMU': ('DIP_IMU', data_path('DIP_IMU', 'JOINTS_NPY'), '*.npy'),
    'UIP-DB': ('UIP-DB/test', data_path('UIP-DB', 'test', 'JOINTS_NPY'), '*.npy'),
}


def build_eval_data(exp_dir, datasets):
    return {
        d: {'WiP (ours)': [
            natsorted(glob.glob(f'{exp_dir}/{POS_SOURCES[d][0]}/*.npy')),
            natsorted(glob.glob(f'{POS_SOURCES[d][1]}/{POS_SOURCES[d][2]}')),
        ]}
        for d in datasets
    }


def eval_pos(eval_data):

    for dataset in eval_data:
        if len(eval_data[dataset]) == 0:
            continue
        eval_dicts = []
        for model in eval_data[dataset]:
            pred_lst = [torch.from_numpy(np.load(x)) for x in eval_data[dataset][model][0]] # if not x.endswith('preds_28.npy')]
            gt_lst = [torch.from_numpy(np.load(x)) for x in eval_data[dataset][model][1]] # if not x.endswith('gt_28.npy')]

            model_eval_dicts = []
            evaluator = MotionEvaluator()
            for i, (p,g) in enumerate(zip(pred_lst, gt_lst)):
                
                if model == 'TIP':
                    evaluator.ef_joint_mask = [0, 11, 15, 19, 3, 6][1:]

                if 'MA-DB' in dataset:
                    evaluator.fps = 20
                    g_ = torch.zeros_like(p, dtype=torch.float32)
                    p_ = p.clone()
                    # g_ = p.clone()
                    p_[:, amass_joints.sparse_joints] = p[:, amass_joints.sparse_joints].float()
                    g_[:, amass_joints.sparse_joints] = g.float()
                    g = g_
                    p = p_
                elif dataset == 'DanceDB' and 'WiP' in model:
                    p = p[::2]
                    g = g[::2]
                
                if dataset == 'UIP-DB' and 'ours' in model:
                    g = g[..., [1,0,2]]
                    g[... ,1] *= -1

                if len(g) < evaluator.fps:
                    print('----')
                    continue

                ### smoothing ###
                def gaussian_1d_filter(sigma, kernel_size):
                    if kernel_size % 2 == 0:
                        raise ValueError("Kernel size must be odd.")
                    x = np.arange(-kernel_size // 2, kernel_size // 2)
                    gaussian_k = np.exp(-(x**2) / (2 * sigma**2))
                    gaussian_k[(window_size // 2)+1:] = 0
                    return gaussian_k / gaussian_k.sum()  # Normalize the filter

                # window_size = 11
                # kernel = gaussian_1d_filter(sigma=3, kernel_size=window_size)
                # _, J, C = p.shape
                # for j in range(J):
                #     for c in range(C):
                #         p[:, j, c] = torch.from_numpy(np.convolve(p[:, j, c], kernel, mode='same'))
                ### smoothing ###

                res = evaluator(p, g)
                model_eval_dicts.append(res)
            eval_dicts.append(model_eval_dicts)

        eval_dict_agg = {}
        for k in res:
            eval_dict_agg[k] = []
            for m_ed in eval_dicts:
                mean = torch.stack([d[k][0] for d in m_ed]).mean().item()
                eval_dict_agg[k] += [[mean]]
                # std = torch.stack([d[k][1] for d in m_ed]).std().item()
                # eval_dict_agg[k] += [[mean, std]]

        print(f'\nDataset: {dataset}')
        print_eval_result([eval_dict_agg], model_names=list(eval_data[dataset].keys()))


def load_rots(p):
    try:
        r = torch.as_tensor(np.load(p)['poses']).cuda()
    except:
        print('error load', p)
        return None
    if r.ndim == 3:
        r = r.flatten(1,2)
    j = r.shape[-1] // 3
    r = axis_angle_to_rotation_matrix(r)
    r = r.view(-1, j, 3, 3)[:, :24].float()
    return r


# SMPL-fitted predictions (SMPL_results_*/ folders) vs. AMASS / UIP-DB source .npz
ANG_SOURCES = {
    'TotalCapture': ('TotalCapture/SMPL_results_PPweight2500/*/*.npz',
                     data_path('AMASS', 'extracted', 'TotalCapture', 'TotalCapture', '*', '*.npz')),
    'UIP-DB': ('UIP-DB/test/SMPL_results_PPweight2500/*/*.npz',
               data_path('UIP-DB', 'UIP-DB_source', 'npz', '*.npz')),
}


def build_eval_data_ang(exp_dir, datasets):
    return {
        d: {'WiP (ours)': [
            natsorted(glob.glob(f'{exp_dir}/{ANG_SOURCES[d][0]}')),
            natsorted(glob.glob(ANG_SOURCES[d][1])),
        ]}
        for d in datasets
    }


def eval_ang(eval_data_ang):
    for dataset in eval_data_ang:
        if len(eval_data_ang[dataset]) == 0:
            continue
        eval_dicts = []
        for model in eval_data_ang[dataset]:
            pred_lst = [load_rots(x) for x in eval_data_ang[dataset][model][0]]
            gt_lst = [load_rots(x) for x in eval_data_ang[dataset][model][1] if 'neutral_stagei' not in x]

            model_eval_dicts = []
            evaluator = MotionEvaluator()
            for i, (p,g) in enumerate(zip(pred_lst, gt_lst)):
                res = evaluator.forward_ang(p, g)
                model_eval_dicts.append(res)
            eval_dicts.append(model_eval_dicts)

        eval_dict_agg = {}
        for k in res:
            eval_dict_agg[k] = []
            for m_ed in eval_dicts:
                mean = torch.stack([d[k][0] for d in m_ed]).mean().item()
                eval_dict_agg[k] += [[mean]]

        print(f'\nDataset: {dataset}')
        print_eval_result([eval_dict_agg], model_names=list(eval_data_ang[dataset].keys()))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Evaluate WiP predictions produced by scripts/generate.py')
    parser.add_argument('--exp_dir', required=True,
                        help='experiment folder holding the per-dataset prediction folders (e.g. checkpoints/wip_sii)')
    parser.add_argument('--metrics', choices=['pos', 'ang', 'both'], default='pos',
                        help='pos: joint-position metrics; ang: SIP / vertex error (needs SMPL-fitted .npz results)')
    parser.add_argument('--datasets', nargs='+', default=['TotalCapture'],
                        help=f'positional: {list(POS_SOURCES)}; angular: {list(ANG_SOURCES)}')
    args = parser.parse_args()

    if args.metrics in ('pos', 'both'):
        eval_pos(build_eval_data(args.exp_dir, [d for d in args.datasets if d in POS_SOURCES]))
    if args.metrics in ('ang', 'both'):
        eval_ang(build_eval_data_ang(args.exp_dir, [d for d in args.datasets if d in ANG_SOURCES]))
