import torch.utils.data as data
import torch
from numpy import load
import os
from datasets import Dataset, load_from_disk
from utils.constants import data_path
from .utils import get_orientation_from_pos, hh_normalize, get_quaternions_translations
import pymotion.rotations.dual_quat_torch as dquat
import pymotion.rotations.quat_torch as quat
from torchvision.transforms import Compose
from tqdm import tqdm
import json
import pickle


class NymeriaDataset(data.Dataset):
    METADATA = {
        'dataset_root': data_path('Nymeria', 'processed'),
        'split_ratio': {'train': .99, 'eval': .01, 'test': .0}
    }
    PROP_NAMES = ['poses']

    def __init__(self, cfg, mode, logger, load_cached=False):
        from . import TRANSFORMS, nymeria_joints

        super(NymeriaDataset, self).__init__()
        self.mode = mode
        self.logger = logger
        self.cfg = cfg[cfg.dataset_name]
        self.dataset_name = 'numeria'
        self.num_joints = self.cfg.num_joints
        if len(self.cfg.transforms) > 0:
            self.transforms = Compose([TRANSFORMS[k](**v) for k,v in self.cfg.transforms.items()])
        else:
            self.transforms = None
        self.seq_length = self.cfg.seq_length
        self.freq = None if self.cfg.freq == 'default' else self.cfg.freq
        self.stride = self.cfg.stride
        self.include_orientations = getattr(self.cfg, 'include_orientations', True)
        if self.include_orientations:
            self.PROP_NAMES += ['orients']
        self.as_dquats = getattr(cfg, 'as_dquats', False)
        # if self.as_dquats and 'dquats' not in self.PROP_NAMES:
        #     self.PROP_NAMES += ['dquats']
        self.train_ratio = self.METADATA['split_ratio'][mode]
        self.znorm_pos = getattr(cfg, 'znorm_pos', False)
        self.hh_norm = getattr(cfg, 'hh_norm', False)
        if self.znorm_pos:
            logger.info(f'Note: Z-normalized poses')
        if self.hh_norm:
            self.hh_scale_factors = []
            logger.info(f'Note: Head-hips normalized poses')
        else:
            logger.info(f'Note: No normalization is applied!')
        self.joints = nymeria_joints
        self.dataset = self.build_dataset(mode, load_cached=load_cached)
        print(f'dataset loaded\n\tSplit: {self.mode}\n\tLength: {len(self)}')

    def build_dataset(self, mode, load_cached):
        dataset_name = f'{self.dataset_name}_{self.freq}hz_seqLen{self.seq_length}_stride{self.stride}'
        if self.znorm_pos:
            dataset_name += '_Znorm'
        elif self.hh_norm:
            dataset_name += '_HHnorm'
        if self.include_orientations:
            dataset_name += '_wOrient'
        # if self.as_dquats:
        #     dataset_name += '_asDquats'

        # if False:
        if load_cached and os.path.exists(f'datasets/{dataset_name}_{mode}'):
            print(f'Dataset {dataset_name} exists. Caching it')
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

            # os.makedirs(f'datasets/{dataset_name}_{mode}', exist_ok=True)
            
            dataset = Dataset.from_dict({eval(f"'{pn}'"): getattr(self, pn) for pn in self.PROP_NAMES})
            dataset.save_to_disk(f'datasets/{dataset_name}_{mode}')
            self.logger.info(f'saved dataset in datasets/{dataset_name}_{mode}')

        return dataset

    def load_data(self, session_paths_dict):
        poses = []
        if self.as_dquats:
            dquats = []
        # i = 0
        for y_p in tqdm(session_paths_dict[self.dataset_name]):
            motion_session = torch.from_numpy(load(y_p))

            # zero centering
            pelvis = motion_session[:, 0:1]
            c_motion_session = motion_session - pelvis

            # select joints if needed
            if self.num_joints == 6:
                motion_session = motion_session[:, self.joints.sparse_joints]

            if self.hh_norm:
                assert not self.znorm_pos, 'Cannot apply both z-norm and head-pelvis norm!'
                nc_poses, scale_factor = hh_normalize(c_motion_session, head_idx=self.joints.joint_map['Head'], hips_idx=self.joints.joint_map['Pelvis'])
                self.hh_scale_factors.append((y_p, scale_factor))
            
            if self.as_dquats:
                q, t = get_quaternions_translations(motion_session, root_idx=1)
                q = quat.normalize(q)
                dqs = dquat.from_rotation_translation(q, t)
                dqs = dquat.unroll(dqs, dim=0)
                dquats.append(dqs)

            poses.append(nc_poses)
            # if i > 1000:
            # break
            # i += 1
        poses = torch.cat(poses)
        if self.as_dquats:
            dquats = torch.cat(dquats)

        if self.znorm_pos:
            assert not self.hh_norm, 'Cannot apply both z-norm and head-hips norm!'
            self.mean_pos = poses.mean()
            self.std_pos = poses.std()
            poses = (poses - self.mean_pos) / self.std_pos

        # gt_pwd = []
        # for ps in sparse_poses:
        #     gt_pwd.append(torch.cdist(ps, ps, p=2))
        # gt_pwd = torch.stack(gt_pwd)

        if self.include_orientations:
            orients = self.get_orientations(poses)

        # divide into spatio-temporal instances
        self.poses = self.create_seqs(poses)
        if self.include_orientations:
            self.orients = self.create_seqs(orients)
        if self.as_dquats:
            self.dquats = self.create_seqs(dquats)
            
    def create_seqs(self, data):
        self.logger.info(f'Creating sequences of length {self.seq_length} with stride {self.stride}')
        seqs = []
        C = data.shape[-1]
        if self.stride == self.seq_length:
            # if no overlapping
            if data.shape[0] % self.seq_length > 0:
                pad = torch.zeros(self.seq_length - data.shape[0] % self.seq_length, self.num_joints, C)
                seqs = torch.cat([data, pad], 0).reshape(-1, self.seq_length, self.num_joints, C)
        else:
            self.logger.warn('stride != seq_length, might that time to create seqs..')
            for i in tqdm(range(0, len(data), self.stride)):
                seq = torch.zeros(self.seq_length, self.num_joints, C)
                seq_len = min(self.seq_length, len(data) - i)
                seq[:seq_len] = data[i:i+seq_len]
                seqs.append(seq)
            seqs = torch.cat(seqs, 0)
        return seqs
    
    def get_session_paths(self):
        session_paths_dict = {}
        session_paths = [os.path.join(self.METADATA['dataset_root'], fn) for fn in os.listdir(self.METADATA['dataset_root'])]
        session_paths_dict[self.dataset_name] = session_paths
        return session_paths_dict
    
    def __getitem__(self, index):
        sample = self.dataset[index]
        item = {'x': None,
                'labels': {}}
        
        poses = torch.tensor(sample['poses'])
        if self.transforms is not None:
            poses = self.transforms(poses)

        if self.num_joints == 23:
            sparse_joints = poses[:, self.joints.sparse_joints]
            item['labels']['target_sparse_poses'] = sparse_joints
            gt_pwd = torch.cdist(sparse_joints, sparse_joints, p=2)
        else:
            gt_pwd = torch.cdist(poses, poses, p=2)
        
        item['labels']['target_pos'] = poses
        item['x'] = gt_pwd

        if self.include_orientations:
            orients = torch.tensor(sample['orients'])
        
        if self.as_dquats:
            q, t = get_quaternions_translations(poses, root_idx=1)
            q = quat.normalize(q)
            dquats = dquat.from_rotation_translation(q, t)
            dquats = dquat.unroll(dquats, dim=0)
            item['labels']['target_dquats'] = dquats

        if self.include_orientations:
            item.update({'orients': orients})
        return item
    
    def get_orientations(self, points):
        roll, pitch, yaw = get_orientation_from_pos(points)
        return torch.stack([roll, pitch, yaw], 2)

    def __len__(self):
        return len(self.dataset)
