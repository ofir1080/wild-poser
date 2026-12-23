import torch
import torch.nn as nn
from torch.nn import MSELoss, L1Loss
import torch.nn.functional as F
from scipy.spatial.transform import Rotation
from pymotion.ops.skeleton_torch import from_root_dual_quat
from pymotion.ops.forward_kinematics_torch import fk
from data_utils.utils import get_world_pos_from_dual_quat
from data_utils.utils import get_orientation_from_pos, align_rotation


class CustomLoss(nn.Module):
    def __init__(self):
        super(CustomLoss, self).__init__()
        # Initialize any parameters or constants needed for your loss function

    def forward(self, predictions, targets):
        # Implement your custom loss calculation here
        # predictions: the output from your model
        # targets: the ground truth labels

        # Example calculation (replace with your own logic):
        loss = torch.mean((predictions - targets)**2)

        return loss


class GeodesicLoss(nn.Module):
    def __init__(self, reduction='mean'):
        super(GeodesicLoss, self).__init__()
        self.reduction = reduction

    def forward(self, X, Y):
        """
        X: predicted set of points (B, N, 3)
        Y: ground truth set of points (B, N, 3)
        B: batch size
        N: number of points
        """
        # Normalize the vectors
        X_norm = F.normalize(X, p=2, dim=3)
        Y_norm = F.normalize(Y, p=2, dim=3)

        # Compute the dot product
        dot_product = torch.sum(X_norm * Y_norm, dim=3)

        # Clamp the dot product to avoid numerical instability
        dot_product = torch.clamp(dot_product, -1.0, 1.0)

        # Compute the angle (geodesic distance)
        angle = torch.acos(dot_product)

        if self.reduction == 'mean':
            return angle.mean()
        elif self.reduction == 'sum':
            return angle.sum()
        else:
            return angle


class GeodesicLoss(nn.Module):
    r"""Creates a criterion that measures the distance between rotation matrices, which is
    useful for pose estimation problems.
    The distance ranges from 0 to :math:`pi`.
    See: http://www.boris-belousov.net/2016/12/01/quat-dist/#using-rotation-matrices and:
    "Metrics for 3D Rotations: Comparison and Analysis" (https://link.springer.com/article/10.1007/s10851-009-0161-2).

    Both `input` and `target` consist of rotation matrices, i.e., they have to be Tensors
    of size :math:`(minibatch, 3, 3)`.

    The loss can be described as:

    .. math::
        \text{loss}(R_{S}, R_{T}) = \arccos\left(\frac{\text{tr} (R_{S} R_{T}^{T}) - 1}{2}\right)

    Args:
        eps (float, optional): term to improve numerical stability (default: 1e-7). See:
            https://github.com/pytorch/pytorch/issues/8069.

        reduction (string, optional): Specifies the reduction to apply to the output:
            ``'none'`` | ``'mean'`` | ``'sum'``. ``'none'``: no reduction will
            be applied, ``'mean'``: the weighted mean of the output is taken,
            ``'sum'``: the output will be summed. Default: ``'mean'``

    Shape:
        - Input: Shape :math:`(N, 3, 3)`.
        - Target: Shape :math:`(N, 3, 3)`.
        - Output: If :attr:`reduction` is ``'none'``, then :math:`(N)`. Otherwise, scalar.
    """

    def __init__(self, eps: float = 1e-7, reduction: str = "mean") -> None:
        super().__init__()
        self.eps = eps
        self.reduction = reduction

    def forward(self, preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        R_diffs = input @ target.permute(0, 2, 1)
        # See: https://github.com/pytorch/pytorch/issues/7500#issuecomment-502122839.
        traces = R_diffs.diagonal(dim1=-2, dim2=-1).sum(-1)
        dists = torch.acos(torch.clamp((traces - 1) / 2, -1 + self.eps, 1 - self.eps))
        if self.reduction == "none":
            return dists
        elif self.reduction == "mean":
            return dists.mean()
        elif self.reduction == "sum":
            return dists.sum()
        

class MSE_DQ(nn.Module):
    def __init__(self, lambda_dqs={ 'real': 0.5, 'dual': 0.5 }) -> None:
        super().__init__()
        self.mse = nn.MSELoss()
        self.lambda_root = 1 # param
        self.lambda_dqs = lambda_dqs

    def set_mean(self, mean_dqs):
        self.mean_dqs = mean_dqs.unsqueeze(-1)

    def set_std(self, std_dqs):
        self.std_dqs = std_dqs.unsqueeze(-1)

    def set_offsets(self, offsets):
        self.joint_distances = torch.norm(offsets, dim=1)

    def forward(self, x, labels):
        dquats = x
        target_dquats = labels['target_dquats']

        dquats = dquats.flatten(0,1) #.permute(0, -1, -2) # -> (B*T, 6, 8)
        target_dquats = target_dquats.flatten(0,1) # -> (B*T, 6, 8)
        
        dq_loss_r = self.mse(dquats[...,:4], target_dquats[...,:4])
        dq_loss_d = self.mse(dquats[...,4:], target_dquats[...,4:])
        dq_loss = self.lambda_dqs['real'] * dq_loss_r + self.lambda_dqs['dual'] * dq_loss_d

        return {'loss': dq_loss,
                'loss_dq_r': dq_loss_r,
                'loss_dq_d': dq_loss_d}


class MSE_DQ_FK(nn.Module):
    def __init__(self, lambda_geo=1, lambda_dqs={ 'real': 0.5, 'dual': 0.5 }) -> None:
        super().__init__()
        self.mse = nn.MSELoss(reduction='mean')
        self.lambda_geo = lambda_geo
        self.lambda_dqs = lambda_dqs

    def set_mean(self, mean_dqs):
        self.mean_dqs = mean_dqs.unsqueeze(-1)

    def set_std(self, std_dqs):
        self.std_dqs = std_dqs.unsqueeze(-1)

    def set_offsets(self, offsets):
        self.offsets = offsets  # denormalized
        self.joint_distances = torch.norm(offsets, dim=1)

    def forward(self, x, labels):
        dquats = x
        target_dquats, target_pos = labels['target_dquats'], labels['target_pos']

        dquats = dquats.flatten(0,1) #.permute(0, -1, -2) # -> (B*T, 6, 8)
        target_dquats = target_dquats.flatten(0,1) # -> (B*T, 6, 8)
        target_pos = target_pos.flatten(0, 1) # -> (B*T, 6, 3)
        
        reconst_pos = get_world_pos_from_dual_quat(dquats, 1, zero_centered=True)

        # DQ loss
        dq_loss_r = self.mse(dquats[...,:4], target_dquats[...,:4])
        dq_loss_d = self.mse(dquats[...,4:], target_dquats[...,4:])
        dq_loss = self.lambda_dqs['real'] * dq_loss_r + self.lambda_dqs['dual'] * dq_loss_d
        
        # geometric loss
        geo_loss = self.mse(reconst_pos, target_pos)

        return {'loss': dq_loss + self.lambda_geo * geo_loss,
                'loss_dq_r': dq_loss_r,
                'loss_dq_d': dq_loss_d,
                'loss_geo': geo_loss}
    

class MSE_DQ_FK_PWD(nn.Module):
    def __init__(self, lambda_pwd=1., lambda_geo=1., lambda_dqs={ 'real': 0.5, 'dual': 0.5 }) -> None:
        super().__init__()
        self.mse = nn.MSELoss(reduction='mean')
        self.lambda_geo = lambda_geo
        self.lambda_dqs = lambda_dqs

    def set_mean(self, mean_dqs):
        self.mean_dqs = mean_dqs.unsqueeze(-1)

    def set_std(self, std_dqs):
        self.std_dqs = std_dqs.unsqueeze(-1)

    def set_offsets(self, offsets):
        self.offsets = offsets  # denormalized
        self.joint_distances = torch.norm(offsets, dim=1)

    def forward(self, x, labels):
        dquats = x
        target_dquats, target_pos = labels['target_dquats'], labels['target_pos']

        dquats = dquats.flatten(0,1) #.permute(0, -1, -2) # -> (B*T, 6, 8)
        target_dquats = target_dquats.flatten(0,1) # -> (B*T, 6, 8)
        target_pos = target_pos.flatten(0, 1) # -> (B*T, 6, 3)
        
        reconst_pos = get_world_pos_from_dual_quat(dquats, 1, zero_centered=True)

        x_pwd = torch.cdist(reconst_pos, reconst_pos, p=2)
        y_pwd = torch.cdist(target_pos, target_pos, p=2)

        # DQ loss
        dq_loss_r = self.mse(dquats[...,:4], target_dquats[...,:4])
        dq_loss_d = self.mse(dquats[...,4:], target_dquats[...,4:])
        dq_loss = self.lambda_dqs['real'] * dq_loss_r + self.lambda_dqs['dual'] * dq_loss_d
        pwd_loss = self.mse(x_pwd, y_pwd)
        
        # geometric loss
        geo_loss = self.mse(reconst_pos, target_pos)

        return {'loss': dq_loss + self.lambda_geo * geo_loss,
                'loss_dq_r': dq_loss_r,
                'loss_dq_d': dq_loss_d,
                'loss_pwd': pwd_loss,
                'loss_geo': geo_loss}
    

class MSE_DQ_FK_PWD(nn.Module):
    def __init__(self, lambda_pwd=1., lambda_geo=1., lambda_dqs={ 'real': 0.5, 'dual': 0.5 }) -> None:
        super().__init__()
        self.mse = nn.MSELoss(reduction='mean')
        self.lambda_geo = lambda_geo
        self.lambda_dqs = lambda_dqs

    def set_mean(self, mean_dqs):
        self.mean_dqs = mean_dqs.unsqueeze(-1)

    def set_std(self, std_dqs):
        self.std_dqs = std_dqs.unsqueeze(-1)

    def set_offsets(self, offsets):
        self.offsets = offsets  # denormalized
        self.joint_distances = torch.norm(offsets, dim=1)

    def forward(self, x, labels):
        dquats = x
        target_dquats, target_pos = labels['target_dquats'], labels['target_pos']

        dquats = dquats.flatten(0,1) #.permute(0, -1, -2) # -> (B*T, 6, 8)
        target_dquats = target_dquats.flatten(0,1) # -> (B*T, 6, 8)
        target_pos = target_pos.flatten(0, 1) # -> (B*T, 6, 3)
        
        reconst_pos = get_world_pos_from_dual_quat(dquats, 1, zero_centered=True)

        x_pwd = torch.cdist(reconst_pos, reconst_pos, p=2)
        y_pwd = torch.cdist(target_pos, target_pos, p=2)

        # DQ loss
        dq_loss_r = self.mse(dquats[...,:4], target_dquats[...,:4])
        dq_loss_d = self.mse(dquats[...,4:], target_dquats[...,4:])
        dq_loss = self.lambda_dqs['real'] * dq_loss_r + self.lambda_dqs['dual'] * dq_loss_d
        pwd_loss = self.mse(x_pwd, y_pwd)
        
        # geometric loss
        geo_loss = self.mse(reconst_pos, target_pos)

        return {'loss': dq_loss + self.lambda_geo * geo_loss,
                'loss_dq_r': dq_loss_r,
                'loss_dq_d': dq_loss_d,
                'loss_pwd': pwd_loss,
                'loss_geo': geo_loss}
    

class MSE_PWD(nn.Module):
    def __init__(self, lambd=1.):
        super(MSE_PWD, self).__init__()
        self.mse = nn.MSELoss(reduction='mean')
        self.lambd = lambd

    def forward(self, x, y):
        pwd_x = torch.cdist(x, x, p=2)
        return self.lambd * self.mse(pwd_x, y)
    

class MSE_PWD_ORIENTS(nn.Module):
    def __init__(self, lambdas={ 'pwd': 1., 'orients': 1., 'geo': 1.}):
        super(MSE_PWD_ORIENTS, self).__init__()
        self.mse = nn.MSELoss(reduction='mean')
        self.lambda_pwd, self.lambda_orients, self.lambda_geo = lambdas.values()

    def forward_pwd(self, x, y_pwd):
        x_pos, _ = x
        x_pwd = torch.cdist(x_pos, x_pos, p=2)
        return self.mse(x_pwd, y_pwd)

    def forward_orients(self, x, y):
        x_pos, x_orients = x
        return self.mse(x_orients, y)
    
    def forward_geo(self, x, y):
        pass
    
    def forward(self, x, y):
        y_pwd, y_pos, y_orients = y
        pwd_loss = self.forward_pwd(x, y_pwd)
        orient_loss = self.forward_orients(x, y_orients)
        geo_loss = self.forward_geo(x, y_pos)
        loss_dict = {}
        loss = 0.0
        if pwd_loss is not None:
            loss_dict.update({'loss_pwd': pwd_loss*self.lambda_pwd})
            loss += pwd_loss*self.lambda_pwd
        if orient_loss is not None:
            loss_dict.update({'loss_orients': orient_loss*self.lambda_orients})
            loss += orient_loss*self.lambda_orients
        if geo_loss is not None:
            loss_dict.update({'loss_geo': geo_loss*self.lambda_geo})
            loss += geo_loss*self.lambda_geo
        loss_dict.update({'loss': loss})
        return loss_dict
    
    @staticmethod
    def get_dist_mats(x):
        diff = x.unsqueeze(2) - x.unsqueeze(1)
        return torch.sqrt(torch.sum(diff ** 2, dim=-1))


class MSE_PWD_ORIENTS_V2(MSE_PWD_ORIENTS):
    def forward_orients(self, x, y_orients):
        x_pos, x_orients = x
        x_recon_orients = torch.stack(get_orientation_from_pos(x_pos), 2)
        return self.mse(x_orients, y_orients) + self.mse(x_recon_orients, y_orients) + self.mse(x_recon_orients, x_orients)
    
    def forward_geo(self, x, y_pos):
        x_pos, x_orients = x
        return self.mse(align_rotation(x_pos, x_orients), y_pos)


# class MSE_PWD_ORIENTS_V3(MSE_PWD_ORIENTS):
#     def forward_orients(self, x, y):
#         x_pos, x_orients = x
#         return self.mse(get_orientation_from_pos(x_pos), y)


class MSE_VELOCITY(nn.Module):
    def __init__(self, ef_mask=False, dataset_name='amass'):
        super(MSE_VELOCITY, self).__init__()
        self.mse = nn.MSELoss(reduction='mean')
        if ef_mask:
            if dataset_name == 'amass':
                from data_utils import amass_joints
                # only end_factors for  now..
                self.ef_mask = [idx for n,idx in amass_joints.joint_map.items() if ('Hand' in n or 'Foot' in n)]
            else:
                raise NotImplementedError
        
    def forward(self, x_pos, y_pos):
        v_x = x_pos[:, 1:] - x_pos[:, :-1]
        v_y = y_pos[:, 1:] - y_pos[:, :-1]
        loss_velo = self.mse(v_x, v_y)
        return loss_velo


class RigidityLoss(nn.Module):
    def __init__(self, lambda_rigidity=1., dataset_name='amass'):
        if dataset_name == 'nymeria':
            from data_utils import nymeria_joints
            self.relational_map = torch.tensor(nymeria_joints.rigid_relations)
        elif dataset_name == 'amass':
            from data_utils import amass_joints
            self.relational_map = torch.tensor(amass_joints.rigid_relations)
            self.bones_length = torch.tensor(amass_joints.normalized_bones_length)
        else:
            raise NotImplementedError
        super(RigidityLoss, self).__init__()
        self.mse = nn.MSELoss(reduction='mean')
        self.lambda_rigidity = lambda_rigidity

    def forward(self, pwd):
        pwd_delta = torch.abs(pwd[:, 1:] - pwd[:, :-1])
        pwd_delta_symm = (pwd_delta + pwd_delta.transpose(-2, -1)) / 2 # adds also symmentry reg ;)
        bones = pwd_delta_symm[..., self.relational_map[:,0], self.relational_map[:,1]]
        loss = self.lambda_rigidity * (bones**2).mean()
        return loss


class RigidityLossV2(RigidityLoss):
    def forward(self, x_pos):
        x_pos = x_pos.flatten(0, 1)
        bones = x_pos[:, self.relational_map]
        bones_length = torch.linalg.norm(bones[..., 0, :] - bones[..., 1, :], axis=2)
        loss = self.lambda_rigidity * self.mse(bones_length, self.bones_length.to(bones_length).expand_as(bones_length))
        return loss
    
    def forward_pwd(self, x_pwd):
        x_pwd = x_pwd.flatten(0, 1)
        x_pwd = (x_pwd + x_pwd.transpose(-2, -1)) / 2 # adds also symmentry reg ;)
        bones_length = x_pwd[..., self.relational_map[:,0], self.relational_map[:,1]]
        loss = self.lambda_rigidity * self.mse(bones_length, self.bones_length.to(bones_length).expand_as(bones_length))
        return loss


class DoMLoss(nn.Module):
    def __init__(self, lambda_dom=1., dataset_name='amass', direction=[1,0,0]):
        if dataset_name == 'nymeria':
            from data_utils import nymeria_joints
            self.plane_idx = [7,11,4] # -> Right_Shoulder, Left_Shoulder, T8 (upper spine)
        elif dataset_name == 'amass':
            from data_utils import amass_joints
            self.plane_idx = [14,13,9] # -> Right_Collar, Left_Collar, Spine3
        else:
            raise NotImplementedError
        super(DoMLoss, self).__init__()
        self.mse = nn.MSELoss(reduction='mean')
        self.lambda_dom = lambda_dom
        self.direction = torch.tensor([direction])
    
    def _get_dom(self, pos):
        joints = pos[:, :, self.plane_idx].flatten(0, 1)
        doms = F.normalize(torch.linalg.cross(joints[:, 2] - joints[:, 0], joints[:, 0] - joints[:, 1]))
        return doms

    def _get_doms(self, x_pos, y_pos):
        x_doms = self._get_dom(x_pos)
        y_doms = self._get_dom(y_pos)
        return x_doms, y_doms
        
    def forward(self, x_pos, y_pos):
        x_doms, y_doms = self._get_doms(x_pos, y_pos)
        return self.lambda_dom * self.mse(x_doms, torch.tensor([[1,0,0]]).expand(*x_doms.shape).to(x_doms))


class TriEqLoss(nn.Module):
    def __init__(self, lamda=1., tri_samples=18):
        super().__init__()
        self.lamda = lamda
        self.tri_samples = tri_samples
        self.mse = nn.MSELoss()

    def forward(self, x):
        x = x.flatten(0, 1)
        BT, J = x.shape[:2]
        s, m, e = [torch.randint(0, J, (self.tri_samples,)) for _ in range(3)]
        
        d_ik = x[:, s][..., e].transpose(-2, -1)
        d_ij = x[:, s][..., m].transpose(-2, -1)
        d_jk = x[:, m][..., e].transpose(-2, -1)
        err = torch.clamp(d_ik - (d_ij + d_jk), min=0)
        return torch.mean(err**2) * self.lamda


class MSE_PWD_GEO(nn.Module):
    def __init__(self, lambdas={ 'pwd': 0.5, 'geo': 0.5 },
                 velo_term=0.,
                 rigidity_term=0.,
                 rigidity_term_v2=0.,
                 dom_term=0.,
                 acc_term=0.,
                 dataset='amass',
                 geo_mask=None,
                 gravity_term=0,):
        super(MSE_PWD_GEO, self).__init__()
        self.mse = nn.MSELoss(reduction='mean')
        self.mse_geo = nn.MSELoss(reduction='none')
        self.lambda_pwd, self.lambda_geo = lambdas.values()
        self.lambda_velo = velo_term
        self.lambda_rigidity = rigidity_term
        self.lambda_rigidity_v2 = rigidity_term_v2
        self.dom_term = dom_term
        self.gravity_term = gravity_term
        self.acc_term = acc_term

        if self.lambda_velo > 0:
            self.velo_loss = MSE_VELOCITY(ef_mask=True)
        if self.lambda_rigidity > 0:
            self.rigidity_reg = RigidityLoss(self.lambda_rigidity, dataset_name=dataset)
        if self.lambda_rigidity_v2 > 0:
            self.rigidity_reg = RigidityLossV2(self.lambda_rigidity_v2, dataset_name=dataset)
        if self.dom_term > 0:
            self.dom_loss = DoMLoss(self.dom_term, dataset_name=dataset)
        if self.acc_term > 0:
            self.acc_loss = AccLoss(beta=self.acc_term)
        if geo_mask is not None:
            self.geo_mask = geo_mask
        elif dataset == 'nymeria':
            self.geo_mask = list(range(23))
        elif dataset == 'amass':
            # self.geo_mask = list(range(24))
            self.geo_mask = list(range(6))

    def forward(self, x_pos, y_pos):
        x_pwd = torch.cdist(x_pos, x_pos, p=2)
        y_pwd = torch.cdist(y_pos, y_pos, p=2)
        loss_dict = {}
        loss = 0.
        if self.lambda_pwd > 0:
            loss_pwd = self.mse(x_pwd, y_pwd)
            loss_dict['loss_pwd'] = loss_pwd
            loss += self.lambda_pwd*loss_pwd
        if self.lambda_geo > 0:
            loss_geo = self.mse_geo(x_pos, y_pos).mean((0,1))[self.geo_mask].mean()
            loss_dict['loss_geo'] = loss_geo
            loss += self.lambda_geo*loss_geo
        if self.gravity_term:
            pos_z_term = .1*(torch.relu(-x_pos[..., -1])**2).mean()
            loss += pos_z_term
            loss_dict['pos_z_err'] = pos_z_term
            # gravity_term = self.gravity_term*(x_pos[..., -1].norm())
            # loss += gravity_term
            # loss_dict['gravity_err'] = gravity_term
        if self.acc_term > 0:
            acc_err = self.acc_loss(x_pos, y_pos)
            loss += acc_err
            loss_dict['acc_err'] = acc_err

        loss_dict['loss'] = loss

        if self.lambda_velo > 0:
            velo_err = self.velo_loss(x_pos, y_pos)
            loss_dict['velo_err'] = velo_err
            loss_dict['loss'] += self.lambda_velo * velo_err
        if self.lambda_rigidity > 0:
            rig_err = self.rigidity_reg(x_pwd)
            loss_dict['rig_err'] = rig_err
            loss_dict['loss'] += rig_err
        elif self.lambda_rigidity_v2 > 0:
            rig_err = self.rigidity_reg(x_pos)
            loss_dict['rig_err'] = rig_err
            loss_dict['loss'] += rig_err
        if self.dom_term > 0:
            dom_err = self.dom_loss(x_pos, y_pos)
            loss_dict['dom_err'] = dom_err
            loss_dict['loss'] += dom_err

        return loss_dict


class MOCAP_PWD_LOSS(nn.Module):
    def __init__(self,
                 recon_term=0.5,
                 rigidity_term=0.,
                 rigidity_term_v2=0.,
                 tri_term=0.,
                 key_suffix='',
                 dataset='amass'):
        super(MOCAP_PWD_LOSS, self).__init__()
        self.mse = nn.MSELoss(reduction='mean')
        self.key_suffix = key_suffix
        self.lambda_pwd = recon_term
        self.lambda_rigidity = rigidity_term
        self.lambda_rigidity_v2 = rigidity_term_v2
        self.lambda_tri = tri_term

        if self.lambda_rigidity > 0:
            self.rigidity_reg = RigidityLoss(self.lambda_rigidity, dataset_name=dataset)
        if self.lambda_rigidity_v2 > 0:
            self.rigidity_reg = RigidityLossV2(self.lambda_rigidity_v2, dataset_name=dataset)
        if self.lambda_tri > 0:
            self.tri_reg = TriEqLoss(self.lambda_tri)

    def forward(self, x_pwd, y_pwd):
        loss_dict = {f'loss{self.key_suffix}': 0.}
        if self.lambda_pwd > 0:
            loss_pwd = self.mse(x_pwd, y_pwd)
            loss_dict[f'loss_pwd{self.key_suffix}'] = loss_pwd
            loss_dict[f'loss{self.key_suffix}'] += self.lambda_pwd*loss_pwd

        if self.lambda_rigidity > 0:
            rig_err = self.rigidity_reg(x_pwd)
            loss_dict[f'rig_err{self.key_suffix}'] = rig_err
            loss_dict[f'loss{self.key_suffix}'] += rig_err

        if self.lambda_rigidity_v2 > 0:
            rig_err = self.rigidity_reg.forward_pwd(x_pwd)
            loss_dict[f'rig_err{self.key_suffix}'] = rig_err
            loss_dict[f'loss{self.key_suffix}'] += rig_err

        if self.lambda_tri > 0:
            tri_err = self.tri_reg(x_pwd)
            loss_dict[f'tri_err{self.key_suffix}'] = tri_err
            loss_dict[f'loss{self.key_suffix}'] += tri_err

        return loss_dict


class MSE_PWD_GEO_SYNTHETIC_REFS(MSE_PWD_GEO):
    def __init__(self, *args, **kwargs):
        super(MSE_PWD_GEO_SYNTHETIC_REFS, self).__init__(*args, **kwargs)
        self.syn_refs = torch.tensor([[5., 0., 0.], [0., 5., 0.]])
        self.geo_mask += list(range(-len(self.syn_refs), 0))

    def forward(self, x_pos, y_pos):
        for r in self.syn_refs:
            r = r.expand(x_pos.shape[:-2] + (1, 3)).to(x_pos)
            x_pos = torch.cat([x_pos, r], -2)
            y_pos = torch.cat([y_pos, r], -2)
        return super(MSE_PWD_GEO_SYNTHETIC_REFS, self).forward(x_pos, y_pos)

class MSE_PWD_VELOCITY(nn.Module):
    def __init__(self, lambdas={ 'pwd': 0.5, 'velo': 0.5 }):
        super(MSE_PWD_VELOCITY, self).__init__()
        self.mse = nn.MSELoss(reduction='mean')
        self.lambda_pwd, self.lambda_velo = lambdas.values()

    def forward(self, x_pos, y_pos):
        x_pwd = torch.cdist(x_pos, x_pos, p=2)
        y_pwd = torch.cdist(y_pos, y_pos, p=2)
        v_x = x_pos[:, 1:] - x_pos[:, :-1]
        v_y = y_pos[:, 1:] - y_pos[:, :-1]
        loss_pwd = self.mse(x_pwd, y_pwd)
        loss_velo = self.mse(v_x, v_y)
        return {
            'loss':  self.lambda_pwd*loss_pwd + self.lambda_velo*loss_velo,
            'loss_pwd': loss_pwd,
            'loss_velo': loss_velo
            }


class MSE_PWD_GEO_VELOCITY(nn.Module):
    def __init__(self, lambdas={ 'pwd': 0.5, 'velo': 0.5 }):
        super(MSE_PWD_GEO_VELOCITY, self).__init__()
        self.mse = nn.MSELoss(reduction='mean')
        self.lambda_pwd, self.lambda_velo = lambdas.values()

    def forward(self, x_pos, y_pos):
        x_pwd = torch.cdist(x_pos, x_pos, p=2)
        y_pwd = torch.cdist(y_pos, y_pos, p=2)
        v_x = x_pos[:, 1:] - x_pos[:, :-1]
        v_y = y_pos[:, 1:] - y_pos[:, :-1]
        loss_pwd = self.mse(x_pwd, y_pwd)
        loss_velo = self.mse(v_x, v_y)
        return {
            'loss':  self.lambda_pwd*loss_pwd + self.lambda_velo*loss_velo,
            'loss_pwd': loss_pwd,
            'loss_velo': loss_velo
            }


class MAE_PWD_GEO(nn.Module):
    def __init__(self, lambdas={ 'pwd': 0.5, 'geo': 0.5 }, velo_term=0.):
        super(MAE_PWD_GEO, self).__init__()
        self.mse = nn.L1Loss(reduction='mean')
        self.lambda_pwd, self.lambda_geo = lambdas.values()
        self.lambda_velo = velo_term
        if self.lambda_velo > 0:
            self.velo_loss = MSE_VELOCITY()


    def forward(self, x_pos, y_pos):
        x_pwd = torch.cdist(x_pos, x_pos, p=2)
        y_pwd = torch.cdist(y_pos, y_pos, p=2)
        loss_pwd = self.mse(x_pwd, y_pwd)
        loss_geo = self.mse(x_pos, y_pos)

        loss_dict = {
            'loss':  self.lambda_pwd*loss_pwd + self.lambda_geo*loss_geo,
            'loss_pwd': loss_pwd,
            'loss_geo': loss_geo,
        }

        if self.lambda_velo > 0:
            velo_err = self.velo_loss(x_pos, y_pos)
            loss_dict['velo_err'] = velo_err
            loss_dict['loss'] += self.lambda_velo * velo_err
            
        return loss_dict


class MSE_PWD_DENOISE_V1(nn.Module):
    def __init__(self): #, lambdas={ 'pwd': 0.5, 'denoise': 0.5 }):
        super(MSE_PWD_DENOISE_V1, self).__init__()
        self.mse = nn.MSELoss(reduction='mean')
        # self.lambda_pwd, self.lambda_denoise = lambdas.values()

    def forward_pwd(self, x, y_pwd):
        x_pwd = torch.cdist(x, x, p=2)
        return self.mse(x_pwd, y_pwd)

    def forward(self, x, y):
        loss_pwd = self.forward_pwd(x, y)        
        return loss_pwd


class MSE_PWD_DENOISE_V2(nn.Module):
    def __init__(self, alpha=.5, beta=100., gamma=100., tri_samples=10):
        super(MSE_PWD_DENOISE_V2, self).__init__()
        self.mse = nn.MSELoss(reduction='mean')
        self.alpha = alpha  # Weight for pwd loss
        self.beta = beta    # Weight for symm loss
        self.gamma = gamma  # Weight for tri loss
        self.tri_samples = tri_samples

    def forward_pwd(self, x, y):
        return self.mse(x, y)

    def forward_symmetry(self, x):
        trio_diff = (x - x.transpose(-2, -1)) / 2
        return torch.mean(trio_diff**2)

    # def forward_non_negativity(self, x):
    #     return (torch.relu(-x)**2).mean()
    
    # def forward_zero_diagonal(self, x):
    #     return (torch.diagonal(x, dim1=1, dim2=2)**2).mean()
    
    def forward_triangle_inequality(self, x):
        B, J = x.shape[:2]
        s, m, e = torch.randint(0, J, (self.tri_samples,)), torch.randint(0, J, (self.tri_samples,)), torch.randint(0, J, (self.tri_samples,))
        d_ik = x[:, s, e].transpose(-2, -1)
        d_ij = x[:, s, m].transpose(-2, -1)
        d_jk = x[:, m, e].transpose(-2, -1)
        err = d_ik - (d_ij + d_jk)
        loss = torch.mean(torch.clamp(err, min=0) ** 2)
        return loss

    def forward(self, x, y):
        loss_pwd = self.forward_pwd(x, y)
        loss_sym = self.forward_symmetry(x)
        # loss_non_neg = self.forward_non_negativity(x) # redundant
        # loss_diag = self.forward_zero_diagonal(x)     # redundant
        loss_tri = self.forward_triangle_inequality(x)
        loss_dict = {
            'loss': self.alpha * loss_pwd +
                    self.beta * loss_sym +
                    self.gamma * loss_tri,
            'loss_pwd': self.alpha * loss_pwd,
            'loss_sym': self.beta * loss_sym,
            'loss_tri': self.gamma * loss_tri
        }
        return loss_dict


class NormalizedGramLoss(nn.Module):
    def __init__(self, lambd=1.):
        super(NormalizedGramLoss, self).__init__()
        self.mse = nn.MSELoss(reduction='mean')
        self.lambd = lambd
        
    def forward(self, x_pos, y_pos):
        x_pos = F.normalize(x_pos, dim=-1)
        y_pos = F.normalize(y_pos, dim=-1)
        x_norm_gram = x_pos @ x_pos.transpose(-2, -1)
        y_norm_gram = y_pos @ y_pos.transpose(-2, -1)
        loss = self.lambd * self.mse(x_norm_gram, y_norm_gram)
        return loss


class MSE_PWD_DENOISE_V3(MSE_PWD_DENOISE_V2):
    def __init__(self, alpha=10., beta=1., gamma=1., delta=10., tri_samples=10, norm_gram_lamb=0.):
        super(MSE_PWD_DENOISE_V3, self).__init__(alpha, beta, gamma, tri_samples)
        self.delta = delta
        if norm_gram_lamb > 0:
            self.norm_gram_loss = NormalizedGramLoss(norm_gram_lamb)

    def forward(self, x_pwd, x_pos, y_pwd, y_pos=None):
        x_final_pwd = torch.cdist(x_pos, x_pos, p=2)
        # pwd losses
        loss_pwd_1 = self.forward_pwd(x_pwd, y_pwd)
        loss_pwd_2 = self.forward_pwd(x_final_pwd, y_pwd)
        loss_pwd_3 = self.forward_pwd(x_pwd, x_final_pwd) # -> consistency loss

        loss_sym = self.forward_symmetry(x_pwd)
        loss_tri = self.forward_triangle_inequality(x_pwd)
        # return loss_pwd_1 + loss_pwd_2 + loss_pwd_3
        loss_dict = {
            # 'loss': 0.5 * self.alpha * (loss_pwd_1 + loss_pwd_2),
            'loss': 0.5 * self.alpha * (loss_pwd_1
                                        + loss_pwd_2
                                        + loss_pwd_3)
                    + self.beta * loss_sym
                    + self.gamma * loss_tri,
            'loss_pwd_1': loss_pwd_1,
            'loss_pwd_2': loss_pwd_2,
            'loss_pwd_3': loss_pwd_3,
            'loss_sym': loss_sym,
            'loss_tri': loss_tri,
        }
        if hasattr(self, 'norm_gram_loss'):
            assert y_pos is not None
            y_pos = y_pos.flatten(0, 1)
            loss_dict['loss_normalized_gram'] = self.norm_gram_loss(x_pos, y_pos)
            
        return loss_dict


class MSE_PWD_DENOISE_V4(MSE_PWD_DENOISE_V3):
    def forward(self, x_pwd, x_noise, x_pos, y_pwd, y_noise):
        x_final_pwd = torch.cdist(x_pos, x_pos, p=2)
        # pwd losses
        loss_pwd_1 = self.forward_pwd(x_pwd, y_pwd)
        loss_pwd_2 = self.forward_pwd(x_final_pwd, y_pwd)
        loss_pwd_3 = self.forward_pwd(x_pwd, x_final_pwd) # -> consistency loss
        loss_pwd_noise = self.forward_pwd(x_noise, y_noise) # -> consistency loss

        loss_sym = self.forward_symmetry(x_pwd)
        loss_tri = self.forward_triangle_inequality(x_pwd)
        # return loss_pwd_1 + loss_pwd_2 + loss_pwd_3
        loss_dict = {
            # 'loss': 0.5 * self.alpha * (loss_pwd_1 + loss_pwd_2),
            'loss': 0.5 * self.alpha * (loss_pwd_1 + loss_pwd_2 + loss_pwd_3)
                    + self.delta * loss_pwd_noise
                    + self.beta * loss_sym
                    + self.gamma * loss_tri,
            'loss_pwd_1': loss_pwd_1,
            'loss_pwd_2': loss_pwd_2,
            'loss_pwd_3': loss_pwd_3,
            'loss_pwd_noise': loss_pwd_noise,
            'loss_sym': loss_sym,
            'loss_tri': loss_tri,
        }
        return loss_dict


class MSE_PWD_DENOISE_V5(MSE_PWD_DENOISE_V3):
    def forward(self, x_denoised, x_noise, y_pwd, y_noise):
        loss_pwd = self.forward_pwd(x_denoised, y_pwd)
        loss_pwd_noise = self.forward_pwd(x_noise, y_noise) # -> consistency loss

        loss_sym = self.forward_symmetry(x_denoised)
        loss_tri = self.forward_triangle_inequality(x_denoised)
        # return loss_pwd_1 + loss_pwd_2 + loss_pwd_3
        loss_dict = {
            # 'loss': 0.5 * self.alpha * (loss_pwd_1 + loss_pwd_2),
            'loss': self.alpha * loss_pwd +
                    self.delta * loss_pwd_noise +
                    self.beta * loss_sym  +
                    self.gamma * loss_tri,
            'loss_pwd': loss_pwd,
            'loss_pwd_noise': loss_pwd_noise,
            'loss_sym': loss_sym,
            'loss_tri': loss_tri,
        }
        return loss_dict


class MSE_PWD_DENOISE_V6(MSE_PWD_DENOISE_V2):
    def __init__(self, w_pwd=10., w_pwd_latent=10.,w_cons=5., w_noise=10., w_symm=5., w_trieq=5., tri_samples=10):
        super(MSE_PWD_DENOISE_V6, self).__init__()
        w_pwd=.5
        self.mse = nn.MSELoss(reduction='mean')
        self.w_pwd = w_pwd
        self.w_pwd_latent = w_pwd_latent
        self.w_cons = w_cons
        self.w_noise = w_noise
        self.w_symm = w_symm
        self.w_trieq = w_trieq
        self.tri_samples = tri_samples

    def forward(self, x_denoised_in_latent, x_denoised, x_noise, y_pwd, y_noise):

        loss_pwd = self.forward_pwd(x_denoised, y_pwd)
        loss_pwd_latent = self.forward_pwd(x_denoised_in_latent, y_pwd)
        loss_cons = self.forward_pwd(x_denoised_in_latent, x_denoised)
        loss_noise = self.forward_pwd(x_noise, y_noise) # -> consistency loss

        loss_sym = self.forward_symmetry(x_denoised)
        loss_tri = self.forward_triangle_inequality(x_denoised)
        # return loss_pwd_1 + loss_pwd_2 + loss_pwd_3
        loss_dict = {
            'loss': self.w_pwd * loss_pwd +
                    self.w_pwd_latent * loss_pwd_latent +
                    self.w_noise * loss_noise +
                    self.w_symm * loss_sym  +
                    self.w_cons * loss_cons +
                    self.w_trieq * loss_tri,
            'loss_pwd': loss_pwd,
            'loss_pwd_latent': loss_pwd_latent,
            'loss_pwd_noise': loss_noise,
            'loss_sym': loss_sym,
            'loss_tri': loss_tri,
        }
        return loss_dict


class ConsistencyLoss(nn.Module):
    def __init__(self, alpha=1.):
        super(ConsistencyLoss, self).__init__()
        self.alpha = alpha
        self.mse = nn.MSELoss(reduce='mean')

    def forward(self, x_pwd, x_pos):
        return self.mse(x_pwd, torch.cdist(x_pos, x_pos, p=2))


class PWDLoss(nn.Module):
    def __init__(self, alpha=1., beta=1., gamma=1., tri_samples=18):
        super(PWDLoss, self).__init__()
        self.mse = nn.MSELoss(reduction='mean')
        self.alpha = alpha  # Weight for pwd loss
        self.beta = beta    # Weight for symm loss
        self.gamma = gamma  # Weight for tri loss
        self.tri_samples = tri_samples

    def forward_pwd(self, x, y):
        return self.mse(x, y)

    def forward_symmetry(self, x):
        trio_diff = (x - x.transpose(-2, -1)) / 2
        return torch.mean(trio_diff**2)
    
    def forward_triangle_inequality(self, x):
        B, J = x.shape[:2]
        s, m, e = torch.randint(0, J, (self.tri_samples,)), torch.randint(0, J, (self.tri_samples,)), torch.randint(0, J, (self.tri_samples,))
        d_ik = x[:, s, e].transpose(-2, -1)
        d_ij = x[:, s, m].transpose(-2, -1)
        d_jk = x[:, m, e].transpose(-2, -1)
        err = d_ik - (d_ij + d_jk)
        loss = torch.mean(torch.clamp(err, min=0) ** 2)
        return loss

    def forward(self, x, y):
        loss_pwd = self.forward_pwd(x, y)
        loss_sym = self.forward_symmetry(x)
        loss_tri = self.forward_triangle_inequality(x)
        loss_dict = {
            'loss': self.alpha * loss_pwd +
                    self.beta * loss_sym +
                    self.gamma * loss_tri,
            'loss_pwd': self.alpha * loss_pwd,
            'loss_sym': self.beta * loss_sym,
            'loss_tri': self.gamma * loss_tri
        }
        return loss_dict


class AccLoss(nn.Module):
    def __init__(self, beta=.05, loss_type='smooth_l1'):
        super().__init__()
        self.beta = beta
        self.loss_type = loss_type
        
    def forward(self, x, y):
        vel_x = torch.diff(x, dim=1)
        vel_y = torch.diff(y, dim=1)
        acc_x = torch.diff(vel_x, dim=1)
        acc_y = torch.diff(vel_y, dim=1)
    
        if self.loss_type == 'smooth_l1':
            return nn.functional.smooth_l1_loss(
                acc_x,
                acc_y,
                beta=self.beta
            )
        elif self.loss_type == 'mse':
            return torch.mean(acc_x**2)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")


class BLLoss(nn.Module):
    def __init__(self, alpha=1., beta=0.):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.mse = nn.MSELoss(reduce='mean')
        
    def forward(self, x_pos, y_pos):
        loss_dict = {'loss': 0.}

        pos_loss = self.mse(x_pos, y_pos)
        loss_dict.update({'loss_pos': pos_loss})
        loss_dict['loss'] += self.alpha * pos_loss

        if self.beta > 0:
            x_pwd = torch.cdist(x_pos, x_pos, p=2)
            y_pwd = torch.cdist(y_pos, y_pos, p=2)
            pwd_loss = self.beta * self.mse(x_pwd, y_pwd)
            loss_dict.update({'loss_pwd': pwd_loss})
            loss_dict['loss'] += self.beta * pwd_loss
        return loss_dict
    

LOSSES = {
    'mse': MSELoss,
    'mae': L1Loss,
    'geodesic': GeodesicLoss,
    'mse_dq': MSE_DQ,
    'mse_dq_fk': MSE_DQ_FK,
    'mse_dq_fk_pwd': MSE_DQ_FK_PWD,
    'mse_pwd': MSE_PWD,
    'mse_pwd_orients': MSE_PWD_ORIENTS,
    'mse_pwd_orients_v2': MSE_PWD_ORIENTS_V2,
    # 'mse_pwd_orients_v3': MSE_PWD_ORIENTS_V3,
    'mse_pwd_geo': MSE_PWD_GEO,
    'mse_pwd_geo_synthetic_refs': MSE_PWD_GEO_SYNTHETIC_REFS,
    'mae_pwd_geo': MAE_PWD_GEO,
    'mse_pwd_velocity': MSE_PWD_VELOCITY,
    'mse_pwd_denoise_v1': MSE_PWD_DENOISE_V1,
    'mse_pwd_denoise_v2': MSE_PWD_DENOISE_V2,
    'mse_pwd_denoise_v3': MSE_PWD_DENOISE_V3,
    'mse_pwd_denoise_v4': MSE_PWD_DENOISE_V4,
    'mse_pwd_denoise_v5': MSE_PWD_DENOISE_V5,
    'mse_pwd_denoise_v6': MSE_PWD_DENOISE_V6,
    # 'pwd_loss': PWDLoss,
    'pwd_loss': MOCAP_PWD_LOSS,
    'consistency_loss': ConsistencyLoss,
    'bl_loss': BLLoss,
    'none': None
}
