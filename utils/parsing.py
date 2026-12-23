
import argparse
from os.path import join
from .constants import EXPT_ROOT_OUTDIR
from easydict import EasyDict
import yaml
from pathlib import Path


def get_args_from_config(args):
    parsed_args = EasyDict(yaml.safe_load(Path(args.cfg_file).read_text()))
    parsed_args.trainer.output_dir = join(EXPT_ROOT_OUTDIR, args.output_dir)
    return parsed_args.trainer, parsed_args.model, parsed_args.data


def parse_args(namespae):
    return EasyDict({
        k: parse_args(v) if isinstance(v, argparse.Namespace) else v
        for k, v in vars(namespae).items()
    })
