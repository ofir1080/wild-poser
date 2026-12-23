import timm
import torch
import torch.nn as nn
from .losses import LOSSES


class MotionMLPMixer(nn.Module):
    def __init__(self, model_args, data_args, timm_model_name='mixer_l16_224.goog_in21k_ft_in1k', pretrained=False, **kwargs):
        super(MotionMLPMixer, self).__init__()
        self.loss_fn = LOSSES[model_args.loss.type](**model_args.loss.kwargs)
        self.model = timm.create_model(timm_model_name, pretrained=pretrained)
        
        self.model.global_pool = None
        self.model.head = nn.Linear(196, 3)

    def forward(self, x, labels):
        pred = self.model(x.unsqueeze(1))
        loss = self.compute_loss(pred, x) # if self.training else torch.tensor(-1)
        return {'pred': pred, 'loss': loss}
    
    def compute_loss(self, x, labels):
        pwd_pred = torch.cdist(x, x, p=2)
        pwd_gt = labels.squeeze(1)
        return self.loss_fn(pwd_pred, pwd_gt)
    
    @staticmethod
    def get_dist_mats(x):
        diff = x.unsqueeze(2) - x.unsqueeze(1)
        return torch.sqrt(torch.sum(diff ** 2, dim=-1))
