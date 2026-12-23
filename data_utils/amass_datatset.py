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
from utils.constants import data_path


class AMASSDataset(data.Dataset):
    METADATA = {
        'dataset_root': data_path('AMASS', 'processed'),
        'split_ratio': {'train': .99, 'eval': .01, 'test': .0}
    }
    PROP_NAMES = ['poses']
    DATASET_FPS = 60

    def __init__(self, cfg, mode, logger, load_cached=False):
        from . import TRANSFORMS, amass_joints

        super(AMASSDataset, self).__init__()
        self.mode = mode
        self.logger = logger
        self.cfg = cfg[cfg.dataset_name]
        self.dataset_name = cfg.dataset_name.split('_dataset')[0]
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
        if self.as_dquats and 'dquats' not in self.PROP_NAMES:
            self.PROP_NAMES += ['dquats']
        self.include_gmv = getattr(self.cfg, 'include_gmv', False)
        if self.include_gmv:
            self.PROP_NAMES += ['global_movement']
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
        self.joints = amass_joints
        self.dataset = self.build_dataset(mode, load_cached=load_cached)
        self.refs = getattr(self.cfg, 'refs', [])
        if len(self.refs) > 0:
            logger.info(f'Note: Adding synthetic refresences at {self.refs}')
        self.align_xy_surface = getattr(self.cfg, 'align_xy_surface', False)
        self.shuffle_joints = getattr(self.cfg, 'shuffle_joints', False)
        print(f'dataset loaded\n\tSplit: {self.mode}\n\tLength: {len(self)}')

    def build_dataset(self, mode, load_cached):
        dataset_name = f'{self.dataset_name}_{self.freq}hz_seqLen{self.seq_length}_stride{self.stride}'
        if self.znorm_pos:
            dataset_name += '_Znorm'
        elif self.hh_norm:
            dataset_name += '_HHnorm'
        if self.include_orientations:
            dataset_name += '_wOrient'
        if self.as_dquats:
            dataset_name += '_asDquats'
        if self.include_gmv:
            dataset_name += '_withGMov'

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
            if self.dataset_name == 'amass':
                # if ALL amass, combine eval set
                if mode == 'train':
                    splits = list(range(0, self.poses.shape[0], self.poses.shape[0] // 10))
                    for i in range(1, len(splits)):
                        for pn in self.PROP_NAMES:
                            dataset[pn].append(getattr(self, pn)[splits[i-1]+1000:splits[i]])
                elif mode == 'eval':
                    for i in range(0, self.poses.shape[0], self.poses.shape[0] // 10):
                        for pn in self.PROP_NAMES:
                            dataset[pn].append(getattr(self, pn)[i:i+1000])
            else:
                for pn in self.PROP_NAMES:
                    dataset[pn].append(getattr(self, pn))
            for pn in self.PROP_NAMES:
                setattr(self, pn, torch.cat(dataset[pn]))
            # os.makedirs(f'datasets/{dataset_name}_{mode}', exist_ok=True)
            
            dataset = Dataset.from_dict({eval(f"'{pn}'"): getattr(self, pn) for pn in self.PROP_NAMES})
            dataset.save_to_disk(f'datasets/{dataset_name}_{mode}')
            self.logger.info(f'saved dataset in datasets/{dataset_name}_{mode}')

        return dataset

    def load_data(self, dataset_root_path):
        poses = []
        orients = []
        global_movement = []
        if self.as_dquats:
            dquats = []
        # i = 0
        for y_p in tqdm(glob.glob(f'{dataset_root_path}/*.npy')):
            if self.dataset_name.endswith('no_tt'):
                if 'TotalCapture' in y_p and self.mode == 'train':
                    print(f'skipping {y_p}')
                    continue
                elif 'TotalCapture' not in y_p and self.mode == 'eval':
                    continue
            elif self.dataset_name.endswith('no_ddb'):
                if 'DanceDB' in y_p and self.mode == 'train':
                    print(f'skipping {y_p}')
                    continue
                elif 'DanceDB' not in y_p and self.mode == 'eval':
                    continue
            motion_session = torch.from_numpy(load(y_p))
            if self.freq is not None:
                motion_session = motion_session[::(self.DATASET_FPS // self.freq)]
            # zero centering
            pelvis = motion_session[:, self.joints.joint_map['Pelvis']:self.joints.joint_map['Pelvis']+1]
            c_motion_session = motion_session - pelvis
            
            if self.include_gmv:
                trans = motion_session[:, self.joints.joint_map['Pelvis']:self.joints.joint_map['Pelvis']+1]
                # gmv = trans[1:] - trans[:-1]
                # c_motion_session = c_motion_session[:-1]
                
            if self.hh_norm:
                assert not self.znorm_pos, 'Cannot apply both z-norm and head-pelvis norm!'
                nc_poses, scale_factor = hh_normalize(c_motion_session, head_idx=self.joints.joint_map['Head'], hips_idx=self.joints.joint_map['Pelvis'])
                self.hh_scale_factors.append((y_p, scale_factor))
            
            # select joints if needed
            # if self.num_joints == 6:
            #     motion_session = nc_poses[:, self.joints.sparse_joints]

            # if self.as_dquats:
            #     q, t = get_quaternions_translations(motion_session, root_idx=self.joints.joint_map['Pelvis'])
            #     q = quat.normalize(q)
            #     dqs = dquat.from_rotation_translation(q, t)
            #     dqs = dquat.unroll(dqs, dim=0)
            #     dquats.append(dqs)

            # divide into spatio-temporal instances
            poses.append(self.create_seqs(nc_poses))
            if self.include_orientations:
                orients.append(self.create_seqs(self.get_orientations(nc_poses)))
                
            if self.include_gmv:
                global_movement.append(self.create_seqs(trans))
            # if i > 1000:
            # break
            # i += 1
            
        self.poses = torch.cat(poses)
        if self.include_orientations:
            self.orients = torch.cat(orients)
        if self.as_dquats:
            self.dquats = torch.cat(dquats)
        if self.include_gmv:
            self.global_movement = torch.cat(global_movement)

    def create_seqs(self, data):
        self.logger.info(f'Creating sequences of length {self.seq_length} with stride {self.stride}')
        seqs = []
        C = data.shape[-1]
        offset = data.shape[0] % self.seq_length
        if data.shape[1] == 1:
            # a global property
            seqs = data[:-offset].reshape(-1, self.seq_length, 1, C)
        else:
            seqs = data[:-offset].reshape(-1, self.seq_length, len(self.joints.all_joints), C)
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
        if self.include_gmv:
            poses += torch.tensor(sample['global_movement'])
        if self.align_xy_surface:
            poses[..., -1] -= poses[..., -1].min()

        if self.transforms is not None:
            poses = self.transforms(poses)
        if self.shuffle_joints:
            poses = poses[:,list(torch.randperm(24))].contiguous()
        if self.refs is not None:
            for i in range(len(self.refs)):
                ref = torch.as_tensor(self.refs[i]).repeat(self.seq_length, 1, 1)
                poses = torch.cat([poses, ref], 1)
        if self.num_joints == 24:
            sparse_joints = poses[:, self.joints.sparse_joints + list(range(-len(self.refs), 0))]
            item['labels']['target_sparse_poses'] = sparse_joints
            pwds = torch.cdist(poses, poses, p=2)
            item['labels']['target_pwd'] = pwds
            sparse_pwds = pwds[:, self.joints.sparse_joints + list(range(-len(self.refs), 0))][..., self.joints.sparse_joints + list(range(-len(self.refs), 0))]
        else:
            poses = poses[:, self.joints.sparse_joints + [-i for i in range(len(self.refs), 0, -1)]]
            sparse_pwds = torch.cdist(poses, poses, p=2)
            item['labels']['target_pwd'] = sparse_pwds
        
        item['labels']['target_pos'] = poses
        item['x'] = sparse_pwds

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
