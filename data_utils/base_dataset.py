from abc import ABC, abstractmethod
import torch.utils.data as data
import torch
from datasets import Dataset, load_from_disk
import os
from tqdm import tqdm
from .utils import get_orientation_from_pos


class BaseDataset(data.Dataset, ABC):
    METADATA = {}
    PROP_NAMES = []

    def __init__(self, cfg, mode, logger, load_cached=False):
        super(BaseDataset, self).__init__()
        self.mode = mode
        self.logger = logger
        self.cfg = cfg[cfg.dataset_name]
        self.dataset_name = None  # To be set by child class
        self.num_joints = self.cfg.num_joints
        self.seq_length = self.cfg.seq_length
        self.freq = None if self.cfg.freq == 'default' else self.cfg.freq
        self.stride = self.cfg.stride
        self.include_orientations = getattr(self.cfg, 'include_orientations', True)
        self.znorm_pos = getattr(cfg, 'znorm_pos', False)
        self.hh_norm = getattr(cfg, 'hh_norm', False)
        self.dataset = self.build_dataset(mode, load_cached=load_cached)

    def build_dataset(self, mode, load_cached):
        cache_path = os.path.join(self.METADATA['dataset_root'], f'{self.dataset_name}_{mode}_cache')
        if load_cached and os.path.exists(cache_path):
            self.logger.info(f'Loading cached dataset from {cache_path}')
            return load_from_disk(cache_path)

        self.logger.info(f'Building dataset for {mode} split')
        session_paths_dict = self.get_session_paths()
        data_dict = self.load_data(session_paths_dict)

        dataset = Dataset.from_dict(data_dict)
        dataset.save_to_disk(cache_path)
        self.logger.info(f'Cached dataset saved to {cache_path}')
        return dataset

    def load_data(self, session_paths_dict):
        data_dict = {prop: [] for prop in self.PROP_NAMES}
        
        for session_name, session_path in tqdm(session_paths_dict.items(), desc="Loading sessions"):
            session_data = self.load_session(session_path)
            
            for prop in self.PROP_NAMES:
                if prop in session_data:
                    data = session_data[prop]
                    seqs = self.create_seqs(data)
                    data_dict[prop].append(seqs)

        # Concatenate all sequences for each property
        for prop in self.PROP_NAMES:
            if data_dict[prop]:
                data_dict[prop] = torch.cat(data_dict[prop], dim=0)

        return data_dict

    @abstractmethod
    def load_session(self, session_path):
        """
        Load and process data for a single session.
        To be implemented by child classes.
        """
        pass

    def create_seqs(self, data):
        seqs = []
        C = data.shape[-1]
        for i in range(0, len(data), self.stride):
            seq = torch.zeros(self.seq_length, self.num_joints, C)
            seq_len = min(self.seq_length, len(data) - i)
            seq[:seq_len] = data[i:i+seq_len]
            seqs.append(seq)
        return torch.stack(seqs)

    @abstractmethod
    def get_session_paths(self):
        pass

    def __getitem__(self, index):
        sample = self.dataset[index]
        poses = torch.tensor(sample['poses'])
        gt_pwd = torch.tensor(sample['gt_pwd'])
        if self.include_orientations:
            orients = torch.tensor(sample['orients'])

        sample = {'x': gt_pwd, 'labels': {'target_pos': poses}}
        if self.include_orientations:
            sample.update({'orients': orients})
        return sample

    def __len__(self):
        return len(self.dataset)
    
    def get_orientations(self, points):
        roll, pitch, yaw = get_orientation_from_pos(points)
        return torch.stack([roll, pitch, yaw], 2)
