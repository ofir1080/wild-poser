import torch.utils.data as data
import torch
import numpy as np
from torch import nn
from numpy import load
import os
from torch.nn.functional import pad
from datasets import Dataset, load_from_disk
from utils.constants import data_path
from scipy.spatial.distance import pdist, squareform
from tqdm import tqdm
from torchvision.transforms import Compose
from pymotion.io.bvh import BVH
import pymotion.ops.skeleton_torch as skt
import numpy as np
from .utils import get_world_pos_from_dual_quat
from . import *
from .utils import get_orientation_from_pos, hh_normalize

import pymotion.rotations.quat_torch as quat
import pymotion.rotations.dual_quat_torch as dquat



class BVHDataset(data.Dataset):
    METADATA = {
        'phasespace_dataset_root': data_path('raw_data', 'synced'),
        'accad_dataset_root': data_path('ACCAD'),
        'mpipp_dataset_root': data_path('MPIPosePrior', 'datasets', 'bvh'),
        'tt_dataset_root': data_path('TotalCapture', 'bvh_XYZ'),
        'split_ratio': {'train': .9, 'eval': .1, 'test': .0}
    }
    PROP_NAMES = ['rots', 'pos', 'parents', 'offsets', 'end_sites', 'end_sites_parents'] + ['dquats', 'orientations']
    # ADDITIONAL_PROP_NAMES = ['dquats']

    def __init__(self, cfg, mode, logger, load_cached=False):
        from . import TRANSFORMS, tt_kp_map, mpipp_kp_map, accad_kp_map

        super(BVHDataset, self).__init__()
        self.logger = logger
        self.cfg = cfg
        self.mode = mode
        self.source = cfg.bvh_dataset.source
        self.dataset_name = f'bvh_datatset_{self.source}'
        self.num_joints = cfg.bvh_dataset.num_joints
        self.transforms = Compose([TRANSFORMS[k](**v) for k,v in cfg.bvh_dataset.transforms.items()])
        self.seq_length = cfg.bvh_dataset.seq_length
        self.freq = None if cfg.bvh_dataset.freq == 'default' else cfg.bvh_dataset.freq
        self.stride = cfg.bvh_dataset.stride
        self.train_ratio = self.METADATA['split_ratio'][mode]
        self.kp_ids = list(eval(f'{self.source}_kp_map').values())
        self.root_kp_id = eval(f'{self.source}_kp_map')['Hips']
        self.z_norm = getattr(cfg, 'z_norm', False)
        self.hh_norm = getattr(cfg, 'hh_norm', False)
        self.include_orientations = getattr(self.cfg.bvh_dataset, 'include_orientations', False)

        if self.z_norm:
            logger.info(f'Note: Z-normalized poses')
        if self.hh_norm:
            self.hh_scale_factors = []
            logger.info(f'Note: Head-hips normalized poses')
        else:
            logger.info(f'Note: No normalization is applied!')

        self.dataset = self.build_dataset(mode, load_cached=load_cached)
        print(f'dataset loaded\n\tSplit: {self.mode}\n\tLength: {len(self)}')

    def build_dataset(self, mode, load_cached):
        # transforms = 
        dataset_name = f'{self.dataset_name}_{self.freq}hz_seqLen{self.seq_length}_stride{self.stride}'
        if self.z_norm:
            dataset_name += '_Znorm'
        elif self.hh_norm:
            dataset_name += '_HHnorm'
        if self.include_orientations:
            dataset_name += '_wOrient'
        # if False:
        if load_cached and os.path.exists(f'datasets/{dataset_name}_{mode}'):
            print(f'Dataset exists. Caching it')
            dataset = load_from_disk(f'datasets/{dataset_name}_{mode}')
        else:
            print(f'Building dataset {dataset_name}_{mode}')
            if type(self.source) == list:
                # multiple datasets
                ds_names = self.dataset_name.split('_')
                for n in ds_names:
                    assert n in self.dataset_name, 'Dataset name or sources not correct'
            else:
                self.source = [self.source]

            for source in self.source:
                if source in ['phasespace', 'accad', 'mpipp', 'tt']:
                    session_paths = self.get_session_paths(source=source)
                    self.load_data(session_paths, source=source)
                    # dist_mats = self.get_dist_mats(self.st_positions)
                    # assert len(self.st_positions) == len(dist_mats)
                else:
                    raise NotImplementedError('dataset not implemented for this source')
            
            if mode == 'train':
                split_len = int(self.train_ratio * len(self.pos))
                for pn in self.PROP_NAMES:
                    setattr(self, pn, getattr(self, pn)[:split_len])
                # self.st_positions = self.st_positions[:split_len]
                # dist_mats = dist_mats[:split_len]
            elif mode == 'eval':
                split_len = int((1 - self.train_ratio) * len(self.pos))
                for pn in self.PROP_NAMES:
                    setattr(self, pn, getattr(self, pn)[split_len:])
                # self.st_positions = self.st_positions[split_len:]
                # dist_mats = dist_mats[split_len:]

            dataset = Dataset.from_dict({eval(f"'{pn}'"): getattr(self, pn) for pn in self.PROP_NAMES})
            dataset.save_to_disk(f'datasets/{dataset_name}_{mode}')
            self.logger.info(f'saved dataset in datasets/{dataset_name}_{mode}')
        return dataset

    def load_data(self, session_paths, source):
        data = { pn: [] for pn in self.PROP_NAMES }
        if source in ['mpipp', 'accad', 'tt']:
            # from .bvh import Bvh
            if source == 'tt':
                # from . import tt_kp_map, tt_joints_to_remove
                sampling_freq = None
                # kp_idx = list(tt_kp_map.values())
                s = False
                for y_p in tqdm(session_paths):
                    bvh = BVH()
                    bvh.load(y_p)
                    data_ = {k:torch.tensor(v) for k,v in zip(self.PROP_NAMES, bvh.get_data())}
                    data_['rots'] = quat.normalize(data_['rots'])  # make sure all quaternions are unit quaternions
                    data_['parents'][0] = 0  # BVH sets root as None
                    if self.z_norm:
                        data_['offsets'] = (data_['offsets'] - data_['offsets'].mean(0)) / data_['offsets'].std(0)
                    data_['offsets'][0] = torch.zeros(3)  # force to zero offset for root joint
                    
                    # hierarchy = {par.item(): torch.argwhere(data_['parents'] == par).flatten().tolist() for par in set(data_['parents'])}
                    # root_pos = data_['pos'][:, 0]
                    # data_['pos'] = get_world_pos_from_dual_quat(root_pos, data_['offsets'], data_['rots'], hierarchy, zero_centered=True)
                    
                    fake_global_pos = torch.zeros((data_['rots'].shape[0], 3))
                    dquats = skt.to_root_dual_quat(data_['rots'], fake_global_pos, data_['parents'], data_['offsets'])
                    dquats = dquat.unroll(dquats, dim=0)  # ensure continuity
                    data_['dquats'] = dquats
                    data_['pos'] = get_world_pos_from_dual_quat(dquats, root_idx=0, zero_centered=True)
                    if self.hh_norm:
                        assert self.z_norm == False, 'Cannot apply both z-norm and hh-norm'
                        self.logger.warning('Note: Dual Quats are not hh-normalized!')
                        data_['pos'], scale_factor = hh_normalize(data_['pos'], head_idx=6, hips_idx=0)
                        self.hh_scale_factors.append((y_p, scale_factor))
                    data_['orientations'] = torch.stack(get_orientation_from_pos(data_['pos']), 2)

                    ###
                    # fake_global_pos = torch.zeros((len(data_['rots']), 3))
                    # dquats = skt.to_root_dual_quat(data_['rots'], fake_global_pos, data_['parents'], data_['offsets'])
                    # dquats = dquat.unroll(dquats, dim=0)  # ensure continuity
                    # get_world_pos_from_dual_quat(dquats, hierarchy, zero_centered=bool(fake_global_pos.sum() == 0))
                    ###

                    for k in data:
                        data[k].append(data_[k])
                    # if s:
                    #     break
                    # s = True
                    # break
        for k in self.PROP_NAMES:
            if k not in ['rots', 'pos', 'dquats', 'orientations']:
                data[k] = data[k][0]
            else:
                data[k] = torch.cat(data[k])

        # divide into spatio-temporal instances
        self.create_seqs(data)
            
    def create_seqs(self, data):
        for k in data:
            if k in ['parents', 'offsets', 'end_sites', 'end_sites_parents']:
                dim = 1 if k.endswith('parents') else 2
                dim = (numof_samples,) + (1,) * 2
                setattr(self, k, data[k].repeat(*dim))
                continue
            seqs = []
            D, J = data[k].shape[1], data[k].shape[2]
            for i in range(0, len(data[k]), self.stride):
                seq = torch.zeros(self.seq_length, D, J)
                seq_len = min(self.seq_length, len(data[k]) - i)
                seq[:seq_len] = data[k][i:i+seq_len]
                seqs.append(seq)
            numof_samples = len(seqs)
            setattr(self, k, torch.stack(seqs))
    
    def get_session_paths(self, source):
        session_paths = []
        ds_root_path = self.METADATA[f'{source}_dataset_root']

        if source == 'accad':
            for subset in os.listdir(ds_root_path):
                if not os.path.isdir(f'{ds_root_path}/{subset}'):
                    continue
                for bvh_f in os.listdir(f'{ds_root_path}/{subset}'):
                    session_paths.append(os.path.join(ds_root_path, subset, bvh_f))
        elif source == 'mpipp':
            for subset in os.listdir(ds_root_path):
                session_paths += [f'{ds_root_path}/{subset}/{bvh}' for bvh in os.listdir(f'{ds_root_path}/{subset}')]
        elif source == 'tt':
            for subset in os.listdir(ds_root_path):
                if not os.path.isdir(f'{ds_root_path}/{subset}'):
                    continue
                session_paths += [f'{ds_root_path}/{subset}/{bvh}' for bvh in os.listdir(f'{ds_root_path}/{subset}')]
        return session_paths
    
    def __getitem__(self, index):
        sample = self.dataset[index]

        rots = torch.tensor(sample['rots'])
        pos = torch.tensor(sample['pos'])
        parents = torch.tensor(sample['parents'][0])
        offsets = torch.tensor(sample['offsets'])
        if self.include_orientations:
            orients = torch.tensor(sample['orientations'])
        # end_sites = np.array(sample['end_sites'])
        # end_sites_parents = np.array(sample['end_sites_parents'])
        if self.transforms:
            pos = self.transforms(pos)
        
        if 'dquats' in sample:
            dquats = torch.tensor(sample['dquats'])
        else:
            fake_global_pos = torch.zeros((self.seq_length, 3))
            dquats = skt.to_root_dual_quat(rots, fake_global_pos, parents, offsets)
            dquats = dquat.unroll(dquats, dim=0)  # ensure continuity

        # dqs = torch.rand(16,27,8)
        # dqs = torch.from_numpy(dqs).type(torch.float32) # .flatten(start_dim=1, end_dim=2)

        # global_pos = pos[:, self.kp_ids[0], :]
        # displacement = torch.cat(
        #     (torch.zeros((1, 3)), global_pos[1:] - global_pos[:-1]),
        #     dim=0,
        # )[:, None, :]

        # change rotations to (1, n_joints * 4, frames)
        # rots = torch.from_numpy(rots).type(torch.float32)
        # rots = rots.flatten(start_dim=1, end_dim=2).permute(1, 0).unsqueeze(0)
        # offsets = torch.from_numpy(offsets).type(torch.float32)
        # global_pos = global_pos.permute(1, 0).unsqueeze(0) # change global_pos to (1, 3, frames)

        # sparse it
        sparse_dquats = dquats[:, self.kp_ids]
        sparse_pos = pos[:, self.kp_ids]
        sparse_dist_mats = self.get_dist_mats(pos[:, self.kp_ids])
        if self.include_orientations:
            sparse_orients = orients[:, self.kp_ids]

        # sparse_dqs = dqs
        # sparse_pos = pos
        # sparse_dist_mats = self.get_dist_mats(pos)

        sample = {
            'x': sparse_dist_mats,
            'labels': {
                'target_dquats': sparse_dquats,
                'target_pos': sparse_pos,
                }
            }
        if self.include_orientations:
            sample.update({'orients': sparse_orients})
        return sample
    
    def __len__(self):
        return len(self.dataset)

    def get_dist_mats(self, st_positions):
        # in_shape = st_positions.shape
        # B, C, J = in_shape[-2], in_shape[-1]
        # L, S, C, P = st_positions.shape
        p_list = st_positions.transpose(2, 1)
        d_list = np.asarray([squareform(pdist(p_seq.T)) for p_seq in p_list])
        # out_shape = tuple(in_shape[:-2]) + (self.num_joints, self.num_joints)
        return torch.tensor(d_list, dtype=torch.float32)


if __name__ == '__main__':
    # ds = Ciholas(cfg=cfg, mode='train')
    print()
