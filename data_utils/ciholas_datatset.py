import torch.utils.data as data
import torch
import numpy as np
from torch import nn
from numpy import load
import os
from torch.nn.functional import pad
from datasets import Dataset, load_from_disk
from utils.constants import data_path
from .utils import get_orientation_from_pos
from tqdm import tqdm
from torchvision.transforms import Compose
from pymotion.io.bvh import BVH
import pymotion.ops.skeleton as sk
import numpy as np
from data_utils.utils import hh_normalize


class CiholasDataset(data.Dataset):
    METADATA = {
        'dataset_root': data_path('raw_data', 'synced'),
        'split_ratio': {'train': .9, 'eval': .1, 'test': .0}
    }
    PROP_NAMES = ['noisy_pwd', 'poses', 'gt_pwd', 'orients']

    def __init__(self, cfg, mode, logger, load_cached=False):
        from . import TRANSFORMS

        super(CiholasDataset, self).__init__()
        self.mode = mode
        self.logger = logger
        self.cfg = cfg[cfg.dataset_name]
        self.dataset_name = 'chiolas'
        self.num_joints = self.cfg.num_joints
        self.session_ids = self.cfg.session_ids
        if self.cfg.transforms is not None:
            self.transforms = getattr(self.cfg, 'transforms', Compose([TRANSFORMS[k](**v) for k,v in self.cfg.transforms.items()]))
        else:
            self.transforms = None
        self.seq_length = self.cfg.seq_length
        self.freq = None if self.cfg.freq == 'default' else self.cfg.freq
        self.stride = self.cfg.stride
        self.include_orientations = getattr(self.cfg, 'include_orientations', True)
        self.train_ratio = self.METADATA['split_ratio'][mode]
        self.znorm_pos = getattr(cfg.bvh_dataset, 'znorm_pos', False)
        self.hh_norm = getattr(cfg, 'hh_norm', False)
        if self.znorm_pos:
            logger.info(f'Note: Z-normalized poses')
        if self.hh_norm:
            self.hh_scale_factors = []
            logger.info(f'Note: Head-hips normalized poses')
        else:
            logger.info(f'Note: No normalization is applied!')
        self.dataset = self.build_dataset(mode, load_cached=load_cached)
        self.refs = getattr(self.cfg, 'refs', [])
        if len(self.refs) > 0:
            logger.info(f'Note: Adding synthetic refresences at {self.refs}')
        print(f'dataset loaded\n\tSplit: {self.mode}\n\tLength: {len(self)}')

    def build_dataset(self, mode, load_cached):
        dataset_name = f'{self.dataset_name}_{self.freq}hz_seqLen{self.seq_length}_stride{self.stride}_sessIds{"-".join([str(s) for s in self.session_ids])}'
        if self.znorm_pos:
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
            print(f'Building dataset {dataset_name}')
            session_paths_dict = self.get_session_paths()
            self.load_data(session_paths_dict)
            
            if mode == 'train':
                split_len = int(self.train_ratio * len(self.poses))
                for pn in self.PROP_NAMES:
                    setattr(self, pn, getattr(self, pn)[:split_len])
            elif mode == 'eval':
                split_len = int((1 - self.train_ratio) * len(self.poses))
                for pn in self.PROP_NAMES:
                    setattr(self, pn, getattr(self, pn)[split_len:])

            dataset = Dataset.from_dict({eval(f"'{pn}'"): getattr(self, pn) for pn in self.PROP_NAMES})
            dataset.save_to_disk(f'datasets/{dataset_name}_{mode}')
            self.logger.info(f'saved dataset in datasets/{dataset_name}_{mode}')

        # def to_tensor(example):
        #     y = [torch.tensor(yi) for yi in example]
        #     return {'y': y}
        
        # dataset.set_transform(to_tensor, columns=['st_dist_mats', 'st_3d_pos'])
        return dataset

    def load_data(self, session_paths_dict):
        # ciholas (input: noisy distance matrices)
        noisy_pwd = []
        for y_p in session_paths_dict['ciholas']:
            noisy_pwd.append(torch.from_numpy(load(y_p)))

        # phasespace (input: 3D positions)
        poses = []
        gt_pwd = []
        for i, y_p in enumerate(session_paths_dict['phasespace']):
            poses.append(torch.from_numpy(load(y_p)).transpose(1, 2))
            gt_pwd.append(torch.cdist(poses[-1], poses[-1]))
            if self.hh_norm:
                assert not self.znorm_pos, 'Cannot apply both z-norm and head-pelvis norm!'
                poses[-1], scale_factor = hh_normalize(poses[-1], head_idx=3, hips_idx=1)
                gt_pwd[-1] *= scale_factor
                noisy_pwd[i] *= scale_factor
                self.hh_scale_factors.append((y_p, scale_factor))
                
        poses = torch.cat(poses)
        gt_pwd = torch.cat(gt_pwd)

        noisy_pwd = torch.cat(noisy_pwd)
        noisy_pwd = torch.nan_to_num(noisy_pwd) # -> nan to zero (diagonal)

        if self.include_orientations:
            orients = self.get_orientations(poses)

        # divide into spatio-temporal instances
        self.noisy_pwd = self.create_seqs(noisy_pwd)
        self.poses = self.create_seqs(poses)
        self.gt_pwd = self.create_seqs(gt_pwd)
        self.orients = self.create_seqs(orients)
            
    def create_seqs(self, data):
        seqs = []
        C = data.shape[-1]
        for i in range(0, len(data), self.stride):
            seq = torch.zeros(self.seq_length, self.num_joints, C)
            seq_len = min(self.seq_length, len(data) - i)
            seq[:seq_len] = data[i:i+seq_len]
            seqs.append(seq)
        return torch.stack(seqs)
    
    def get_session_paths(self):
        session_paths_dict = {}
        for source in ['ciholas', 'phasespace']:
            fn = 'pos' if source == 'phasespace' else 'dist'
            session_paths = []
            sess_ids = [str(sid).zfill(2) for sid in self.cfg.session_ids]
            session_paths = []
            for s_id in sess_ids:
                path = os.path.join(self.METADATA['dataset_root'], f'session{s_id}', source, f'{fn}_mats.npy')
                session_paths.append(path)
            session_paths_dict[source] = session_paths
        return session_paths_dict
    
    def __getitem__(self, index):
        sample = self.dataset[index]

        poses = torch.tensor(sample['poses'])
        if self.transforms is not None:
            raise NotImplementedError
        if self.refs:
            for i in range(len(self.refs)):
                ref = torch.as_tensor(self.refs[i]).repeat(self.seq_length, 1, 1)
                poses = torch.cat([poses, ref], 1)
                gt_pwd = torch.cdist(poses, poses, p=2)
                noisy_pwd = gt_pwd.clone()
                noisy_pwd[:, :6,:6] = torch.tensor(sample['noisy_pwd'])
                noisy_pwd = noisy_pwd.contiguous()
        else:
            gt_pwd = torch.cdist(poses, poses, p=2)
            noisy_pwd = torch.tensor(sample['noisy_pwd'])
        if self.include_orientations:
            orients = torch.tensor(sample['orients'])

        sample = {'x': noisy_pwd,
                'labels': {'target_pos': poses, 'gt_pwd': gt_pwd}}
        if self.include_orientations:
            sample.update({'orients': orients})
        return sample
    
    def get_orientations(self, points):
        roll, pitch, yaw = get_orientation_from_pos(points)
        return torch.stack([roll, pitch, yaw], 2)

    def __len__(self):
        return len(self.dataset)

if __name__ == '__main__':
    # ds = Ciholas(cfg=cfg, mode='train')
    print()
