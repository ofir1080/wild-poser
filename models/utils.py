
import torch
from torch import nn
from safetensors.torch import load_file
from transformers.utils import logging
import inspect

logging.set_verbosity_info()
logger = logging.get_logger(__name__)


def retrieve_name(var):
    callers_local_vars = inspect.currentframe().f_back.f_locals.items()
    return [var_name for var_name, var_val in callers_local_vars if var_val is var]


class HeadWithMSELoss(nn.Module):
    def __init__(self, in_dim, out_dim, lambd=1, loss='mse', name='unamed_head'):
        from .losses import LOSSES
        super(HeadWithMSELoss, self).__init__()
        self.lamb = lambd
        self.head = nn.Sequential(
            nn.Linear(in_dim, in_dim // 4),
            nn.ReLU(),
            nn.Linear(in_dim // 4, out_dim)
        )
        logger.info(f'Head "{name}" dims:{in_dim}->{in_dim // 4}->{out_dim}')
        self.loss_fn = LOSSES[loss](reduction='mean')

    def forward(self, logits, labels=None):
        preds = self.head(logits)
        loss = self.lamb * self.loss_fn(preds, labels) if labels is not None else None
        return preds, loss


def load_model_from_safetensors(model, safetensors_path):
    if not safetensors_path.endswith('model.safetensors'):
        safetensors_path = safetensors_path + '/model.safetensors'
    loaded_state_dict = load_file(safetensors_path)
    model_state_dict = model.state_dict()
    new_state_dict = {}

    for name, param in loaded_state_dict.items():
        if name in model_state_dict:
            if param.shape == model_state_dict[name].shape:
                new_state_dict[name] = param
            else:
                logger.warn(f"Warning: Size mismatch for {name}. Expected {model_state_dict[name].shape}, got {param.shape}. Skipping.")
        else:
            logger.warn(f"Warning: {name} not found in model architecture. Skipping.")

    model.load_state_dict(new_state_dict, strict=False)

    missing_keys = set(model_state_dict.keys()) - set(new_state_dict.keys())
    if missing_keys:
        logger.warn("Warning: The following keys were not found in the loaded state dict:")
        for key in missing_keys:
            logger.warn(f"  - {key}")

    logger.warn(f"Model {model.__module__} loaded successfully with warnings for mismatched or missing weights.")
    return model


def freeze_module(module):
    for param in module.parameters():
        param.requires_grad = False
    logger.warn(f"Module {module.__module__} is frozen")


import torch
import torch.nn as nn

class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.multihead_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        
    def forward(self, x, context):
        q = self.query(x)
        k = self.key(context)
        v = self.value(context)
        attn_output, _ = self.multihead_attn(q, k, v)
        return attn_output
