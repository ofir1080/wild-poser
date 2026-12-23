import torch.utils.data as data
import torch
from numpy import load
import os
from datasets import Dataset, load_from_disk
from .utils import get_orientation_from_pos, hh_normalize, get_quaternions_translations
import pymotion.rotations.dual_quat_torch as dquat
import pymotion.rotations.quat_torch as quat
from torchvision.transforms import Compose
from tqdm import tqdm
import json
import pickle
import glob
from natsort import natsorted
from utils.constants import data_path


mode = 'test'

class MADBDataset(data.Dataset):
    METADATA = {
        'dataset_root': data_path('MA-DB', 'synced'),
        'split_ratio': {'train': .0, 'eval': .0, 'test': 1.}
    }
    PROP_NAMES = ['poses', 'uwbs']
    DATASET_FPS = 20

    def __init__(self, cfg, mode, logger, load_cached=False):
        from . import madb_joints
        
        super(MADBDataset, self).__init__()
        self.mode = 'test'
        self.logger = logger
        self.cfg = cfg[cfg.dataset_name]
        self.dataset_name = cfg.dataset_name.split('_dataset')[0]
        self.num_joints = self.cfg.num_joints
        self.transforms = None
        self.freq = self.DATASET_FPS if self.cfg.freq == 'default' else self.cfg.freq
        self.include_orientations = getattr(self.cfg, 'include_orientations', True)
        self.include_gmv = getattr(self.cfg, 'include_gmv', False)
        if self.include_gmv:
            self.PROP_NAMES += ['global_movement']
        self.hh_norm = getattr(cfg, 'hh_norm', False)
        if self.hh_norm:
            self.hh_scale_factors = []
            logger.info(f'Note: Head-hips normalized poses')
        else:
            logger.info(f'Note: No normalization is applied!')
        self.joints = madb_joints
        self.amass_mapping = madb_joints.amass_mapping
        self.dataset = self.build_dataset(load_cached=load_cached)
        self.align_xy_surface = getattr(self.cfg, 'align_xy_surface', False)
        self.shuffle_joints = getattr(self.cfg, 'shuffle_joints', False)
        print(f'dataset loaded\n\tSplit: {self.mode}\n\tLength: {len(self)}')

    def build_dataset(self, load_cached):
        dataset_name = f'{self.dataset_name}_{self.freq}hz'
        if self.hh_norm:
            dataset_name += '_HHnorm'

        # if False:
        if load_cached and os.path.exists(f'datasets/{dataset_name}_{mode}'):
            print(f'Dataset {dataset_name} exists. Caching it')
            dataset = load_from_disk(f'datasets/{dataset_name}_{mode}')
        else:
            print(f'Building dataset {dataset_name}')
            self.load_data(self.METADATA['dataset_root'])

            # train_split_len = int((1 - self.train_ratio) * len(self.poses))
            # eval_split_len = len(self.poses) - train_split_len
            dataset = {k: [] for k in self.PROP_NAMES}
            for pn in self.PROP_NAMES:
                dataset[pn].append(getattr(self, pn))
            # os.makedirs(f'datasets/{dataset_name}_{mode}', exist_ok=True)
            
            dataset = Dataset.from_dict({eval(f"'{pn}'"): getattr(self, pn) for pn in self.PROP_NAMES})
            dataset.save_to_disk(f'datasets/{dataset_name}_{mode}')
            self.logger.info(f'saved dataset in datasets/{dataset_name}_{mode}')
        return dataset

    def load_data(self, dataset_root_path):
        poses = []
        uwbs = []
        session_name = []
        for i, (pos_path, uwb_path) in enumerate(tqdm(zip(natsorted(glob.glob(f'{dataset_root_path}/**/gt_pos.npy')), natsorted(glob.glob(f'{dataset_root_path}/**/uwb.npy'))))):
            pos = torch.from_numpy(load(pos_path)) # Tx9x3
            uwb = torch.from_numpy(load(uwb_path)) # Tx9x9
            assert len(pos) == len(uwb)
            # reorder to align with training set
            pos = pos[:, self.amass_mapping]
            uwb = uwb[:, self.amass_mapping][:, :, self.amass_mapping]
            
            # centerize
            pos[..., :-3, [0,1]] -= pos[:1, :1, [0,1]]

            if self.hh_norm:
                nc_poses, scale_factor = hh_normalize(pos, head_idx=1, hips_idx=0)
                scale_factor = 1.8
                nc_poses = pos * scale_factor
                # nc_poses[:, -3:] = pos[:, -3:]
                nc_uwb = uwb.clone()
                nc_uwb[:, :-3, :-3] = uwb[:, :-3, :-3] * 1.8
                # nc_uwb = uwb * scale_factor
                self.hh_scale_factors.append((pos_path, scale_factor))
            poses.append(torch.as_tensor(nc_poses))
            uwbs.append(torch.as_tensor(nc_uwb))
            session_name.append((i, os.path.basename(os.path.dirname(pos_path))))

        self.poses = poses
        self.uwbs = uwbs
        self.session_name = session_name

    def __getitem__(self, index):
        sample = self.dataset[index]
        item = {'x': None,
                'labels': {}}
        
        poses = torch.tensor(sample['poses'])
        poses[:, -1, 1] = (poses[:, -1, 1] / poses[:, -1, 1]) * 3
        poses[:, -2, 0] = (poses[:, -2, 0] / poses[:, -2, 0]) * 3
        uwbs = torch.tensor(sample['uwbs'])

        if self.align_xy_surface:
            poses[..., -1] -= poses[..., -1].min()
        
        item['labels']['target_pos'] = poses
        item['labels']['target_pwd'] = torch.cdist(poses, poses)
        item['x'] = uwbs
        return item
    
    def get_orientations(self, points):
        roll, pitch, yaw = get_orientation_from_pos(points)
        return torch.stack([roll, pitch, yaw], 2)

    def __len__(self):
        return len(self.dataset)


