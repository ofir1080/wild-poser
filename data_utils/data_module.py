from easydict import EasyDict
from . import DATASETS
from torch.utils.data import DataLoader, default_collate
from .collators import mocap_data_collator


class DataModule:

    def __init__(self, args, logger=None, load_cached=True):
        self.cfg = EasyDict(args)
        self.logger = logger
        self.dataset_name = self.cfg.dataset_name
        for mode in ['train', 'eval']: # , 'test']:
            dataset = self.get_dataset(mode=mode, load_cached=load_cached)
            setattr(self, f'{mode}_dataset', dataset)
        self.data_collator = mocap_data_collator

    def get_dataset(self, mode, load_cached):
        if not hasattr(self, f'{mode}_dataset'):
            dataset_class = DATASETS[self.dataset_name]
            return dataset_class(self.cfg, mode=mode, logger=self.logger, load_cached=load_cached)
        else:
            return getattr(self, f'{mode}_dataset')