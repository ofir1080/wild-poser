import torch.utils.data as data
import torch
from torch import nn
from numpy import load
import os
from torch.nn.functional import pad
from datasets import Dataset, load_from_disk
from utils.constants import data_path


class RangingMoCap(data.Dataset):
    METADATA = {
        'dataset_root': data_path('raw_data', 'synced'),
        'split_ratio': {'train': 90, 'eval':0, 'test': 10}
    }

    def __init__(self, cfg, mode, logger):
        super(RangingMoCap, self).__init__()
        self.cfg = cfg
        self.mode = mode
        self.source = cfg.ranging_mocap.source
        self.dataset_name = f'ranging_mocap_{self.source}'
        self.session_ids = cfg.ranging_mocap.session_ids
        self.logger = logger
        self.transform = cfg.ranging_mocap.transform
        self.seq_length = cfg.ranging_mocap.seq_length
        self.freq = cfg.ranging_mocap.freq
        self.stride = cfg.ranging_mocap.stride

        self.dataset = self.build_dataset(mode)

        print(f'dataset loaded\n\tsplit: {self.mode}\n\tLength: {len(self)}')

    def build_dataset(self, mode):
        dataset_name = f'{self.dataset_name}_{self.freq}hz_seqLen{self.seq_length}_stride{self.stride}_sessIds{'-'.join([str(s) for s in self.session_ids])}'
        if False: # os.path.exists(f'datasets/{dataset_name}_{mode}'):
            dataset = load_from_disk(f'datasets/{dataset_name}_{mode}')
        else:
            session_paths = self.get_session_paths()
            st_distances, st_positions = self.load_data(session_paths)
            dataset = Dataset.from_dict({"x": st_distances, 'y': st_positions})
            dataset.save_to_disk(f'datasets/{dataset_name}_{mode}')
            self.logger.info(f'saved dataset in datasets/{dataset_name}_{mode}')

        def to_tensor(example):
            x, y = example.values()
            x = [torch.tensor(xi) for xi in x]
            y = [torch.tensor(yi) for yi in y]
            return {'x': x, 'y': y}
        dataset.set_transform(to_tensor, columns=['x','y'])
        return dataset

    def load_data(self, session_paths):
        dist_matrices = []
        positions = []
        for x_p, y_p in session_paths:
            dist_matrices.append(torch.from_numpy(load(x_p, allow_pickle=True)))
            positions.append(torch.from_numpy(load(y_p)))
        dist_matrices, positions = torch.cat(dist_matrices), torch.cat(positions)

        self.st_distances = []
        self.st_positions = []
        # divide into spatio-temporal instances
        for i in range(0, len(dist_matrices), self.stride):
            seq = torch.zeros(self.seq_length, 6, 6), torch.zeros(self.seq_length, 3, 6)
            seq[0][:self.seq_length] = dist_matrices[:self.seq_length]
            seq[1][:self.seq_length] = positions[:self.seq_length]
            self.st_distances.append(seq[0])
            self.st_positions.append(seq[1])
        # pad with 0s to make it divisible by seq_length
        # offset = self.seq_length - self.stride % len(dist_matrices)
        # pad_fn = nn.ZeroPad2d((0, 0, 0, 0, 0, offset))
        # for i in range(1, self.seq_length):
        #     self.st_distances[-i] = pad(self.st_distances[-i], (0, 0, 0, 0, 0, offset))
        #     self.st_positions[-i] = pad(self.st_positions[-i], (0, 0, 0, 0, 0, offset))
        return torch.stack(self.st_distances), torch.stack(self.st_positions)
    
    def get_session_paths(self):
        sess_ids = [str(sid).zfill(2) for sid in self.cfg.ranging_mocap.session_ids]
        session_paths = []
        for s_id in sess_ids:
            path_x = os.path.join(self.METADATA['dataset_root'], f'session{s_id}', self.source, 'dist_mats.npy')
            path_y = os.path.join(self.METADATA['dataset_root'], f'session{s_id}', 'phasespace', 'pos_mats.npy')
            session_paths.append((path_x, path_y))
        return session_paths
    
    def __getitem__(self, index):
        x, y = self.dataset[index].values()

        y = y.flatten()
        for t in x:
            t.fill_diagonal_(0)
        return {'x': x, 'y': y}
    
    def __len__(self):
        return len(self.dataset)


if __name__ == '__main__':
    print()