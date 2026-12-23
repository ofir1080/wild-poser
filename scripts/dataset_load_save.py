import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import yaml
from transformers.utils import logging
from easydict import EasyDict
from data_utils.amass_datatset import AMASSDataset


def generate_arrow_ds(cfg):
    logger = logging.get_logger(__name__)
    AMASSDataset(cfg, 'eval', logger, load_cached=False)
    AMASSDataset(cfg, 'train', logger, load_cached=False)
    print('Done')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Build the arrow train/eval datasets (saved under ./datasets) from processed AMASS')
    parser.add_argument('--split', default='data_utils/amass_no_tt.yaml',
                        choices=['data_utils/amass_no_tt.yaml', 'data_utils/amass_no_ddb.yaml'],
                        help='no_tt: hold out TotalCapture (eval on TotalCapture); no_ddb: hold out DanceDB')
    args = parser.parse_args()
    with open(args.split, 'r') as f:
        cfg = EasyDict(yaml.load(f, Loader=yaml.FullLoader)['data'])
    generate_arrow_ds(cfg)
