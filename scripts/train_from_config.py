import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoModelForSequenceClassification, AutoTokenizer, TrainingArguments
from engine.mocap_trainer import MoCapTrainer as Trainer
from transformers.utils import logging
from models.utils import load_model_from_safetensors
import numpy as np
from pathlib import Path
from models.model_factory import get_model
from data_utils.data_module import DataModule
from utils.parsing import get_args_from_config
import argparse
import wandb
import os
import torch
torch.manual_seed(42)
torch.autograd.set_detect_anomaly(True)


logging.set_verbosity_info()
logger = logging.get_logger(__name__)

parser = argparse.ArgumentParser()
parser.add_argument('-cfg', '--cfg_file', default='expts/text_expt/training_args.yaml', type=str)
parser.add_argument('-od', '--output_dir', default='./results', type=str)
parser.add_argument('--local-rank', default='0', type=str)
args = parser.parse_args()

def train():

    training_args, model_args, data_args = get_args_from_config(args)

    DEBUG_MODE = os.environ.get('DEBUG_MODE', 'False') == 'True'
    if not DEBUG_MODE and training_args.report_to == 'wandb':
        wandb.init(project='MoCap',
                   name=args.cfg_file.split('expts/')[-1].replace('/', '_').split('.')[0])
        if wandb.run.sweep_id:
            hyperparams = ['per_device_train_batch_size', 'learning_rate', 'weight_decay', 'max_steps']
            sweep_cfg = wandb.config
            for param in hyperparams:
                if not param in sweep_cfg:
                    logger.warning(f'Hyperparameter {param} not found in sweep config. Using default value.')
                training_args[param] = sweep_cfg[param]
    else:
        training_args.report_to = 'none'

    # Define training arguments
    training_args = TrainingArguments(**training_args)

    model = get_model(model_args=model_args, data_args=data_args)
    if getattr(model_args, 'pretraining_path', None):
        # Load the pre-trained model
        load_model_from_safetensors(model, os.path.join(model_args.pretraining_path, 'model.safetensors'))

    data_module = DataModule(data_args, logger=logger)

    # Define compute_metrics function

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        if isinstance(labels, dict):
            for k in labels:
                labels[k] = torch.from_numpy(labels[k])
        else:
            torch.from_numpy(labels)
        if isinstance(logits, tuple):
            logits = tuple(torch.from_numpy(l) for l in logits)
        elif isinstance(logits, np.ndarray):
            logits = torch.from_numpy(logits)
        else:
            torch.from_numpy(logits)
        return model.compute_metrics(logits, labels)

    # Create Trainer instance
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=data_module.train_dataset,
        eval_dataset=data_module.eval_dataset,
        data_collator=data_module.data_collator,
        compute_metrics=compute_metrics,
    )

    # Train the model
    trainer.train(resume_from_checkpoint=getattr(training_args, 'resume_from_checkpoint', False))

    logger.info('Finished Training')

if __name__ == '__main__':

    train()