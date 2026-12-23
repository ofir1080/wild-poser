import torch
from torch.utils import data
from datasets import Dataset, load_from_disk
import os
import pymotion.ops.skeleton_torch as skt

from .utils import get_world_pos_from_dual_quat
from .utils import get_orientation_from_pos, align_rotation
from .utils import MAX_INT


def set_seed(seed):
    # np.random.seed(seed)
    torch.manual_seed(seed)
    # random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

SEED = 42
set_seed(SEED)


class Pretraining_DeepMDSDataset(data.Dataset):
    def __init__(self, cfg, mode=None, logger=None, **kwargs):
        super(Pretraining_DeepMDSDataset, self).__init__()
        dataset_name = 'random_deep_mds_dataset'
        self.cfg = cfg[cfg.dataset_name]
        train_eval_ratio = 0.1
        self.logger = logger
        self.num_samples = int(train_eval_ratio * self.cfg.num_samples) if mode != 'train' else int((1 - train_eval_ratio) * self.cfg.num_samples)
        self.min_value = self.cfg.min_value
        self.max_value = self.cfg.max_value
        self.include_orientations = getattr(self.cfg, 'include_orientations', False)
        self.mode = mode
        dataset_path = f'datasets/{dataset_name}_{SEED}_Size{self.num_samples}_{mode}'
        if self.include_orientations:
            dataset_path += '_wOrientation'
        if os.path.exists(dataset_path):
        # if False:
            self.logger.info(f"Loading dataset from {dataset_name}..")
            dataset = load_from_disk(dataset_path)
            self.points = dataset['points']
            self.distances = dataset['distances']
            if self.include_orientations:
                self.orientations = dataset['orientations']
        else:
            self.generate_data()
            ds_dict = {
                'points': self.points,
                'distances': self.distances,
            }
            if self.include_orientations:
                ds_dict['orientations'] = self.orientations
            dataset = Dataset.from_dict(ds_dict)
            dataset.save_to_disk(dataset_path)
            self.logger.info(f"Saved dataset to {dataset_name}")
        
    def generate_data(self):
        # drawing and centering
        self.points = torch.rand(self.num_samples, 6, 3) * (self.max_value - self.min_value) + self.min_value
        self.points -= self.points.mean()
        
        if self.include_orientations:
            self.orientations = self.get_orientations()
        # P = align_rotation(self.points, self.orientations)
        self.distances = torch.cdist(self.points, self.points)

    def get_orientations(self):
        roll, pitch, yaw = get_orientation_from_pos(self.points)
        return torch.stack([roll, pitch, yaw], 2)

    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        sample = {
            'x': torch.tensor(self.distances[idx]),
            'labels': {
                'target_pos': torch.tensor(self.points[idx]),
                }
            }
        if self.include_orientations:
            sample.update({'orients': torch.tensor(self.orientations[idx])})
            
        return sample
    



class Pretraining_DeepMDSDataset_Generator(data.Dataset):
    def __init__(self, cfg, mode=None, logger=None, **kwargs):
        super(Pretraining_DeepMDSDataset_Generator, self).__init__()
        self.dataset_name = 'random_deep_mds_dataset_generator'
        self.cfg = cfg[cfg.dataset_name]
        self.logger = logger
        self.min_value = self.cfg.min_value
        self.max_value = self.cfg.max_value
        self.num_joints = self.cfg.num_joints
        self.include_orientations = getattr(self.cfg, 'include_orientations', False)
        self.refs = getattr(self.cfg, 'refs', [])
        self.mode = mode
        
    def get_orientations(self, points):
        roll, pitch, yaw = get_orientation_from_pos(points)
        return torch.stack([roll, pitch, yaw], 2)

    def __len__(self):
        return int(10e6)
    
    def __getitem__(self, idx):
        # drawing and centering
        points = torch.rand(6, 3) * (self.max_value - self.min_value) + self.min_value
        points -= points.mean()
        if self.refs:
            points = torch.cat([points, torch.as_tensor(self.refs)], 0)
        if self.include_orientations:
            orientations = self.get_orientations(points)
        distances = torch.cdist(points, points)

        sample = {
            'x': distances,
            'labels': {
                'target_pos': points,
                }
            }
        if self.include_orientations:
            sample.update({'orients': orientations})
        return sample
    

