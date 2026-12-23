import torch
import torch.nn as nn

class MotionRandomScale(nn.Module):
    def __init__(self, min_scale=0.8, max_scale=1.2):
        super(MotionRandomScale, self).__init__()
        self.min_scale = min_scale
        self.max_scale = max_scale

    def forward(self, motion_sequence):
        scale_factor = torch.rand(1) * (self.max_scale - self.min_scale) + self.min_scale
        scaled_sequence = motion_sequence * scale_factor
        return scaled_sequence

    def __repr__(self):
        return self.__class__.__name__ + f'(min_scale={self.min_scale}, max_scale={self.max_scale})'


class SpineToOrigin(nn.Module):
    def __init__(self, spine_index=0):
        super(SpineToOrigin, self).__init__()
        self.spine_index = 0

    def forward(self, skeleton):
        spine_coords = skeleton[..., [self.spine_index]]
        return skeleton - spine_coords

    def __repr__(self):
        return self.__class__.__name__ + f'(spine_index={self.spine_index})'


import torch
import torch.nn as nn

class RandomRotation(nn.Module):
    def __init__(self):
        super(RandomRotation, self).__init__()

    def forward(self, points):
        theta_x = torch.rand(1) * 2 * torch.pi
        theta_y = torch.rand(1) * 2 * torch.pi
        theta_z = torch.rand(1) * 2 * torch.pi

        Rx = torch.tensor([
            [1, 0, 0],
            [0, torch.cos(theta_x), -torch.sin(theta_x)],
            [0, torch.sin(theta_x), torch.cos(theta_x)]
        ])

        Ry = torch.tensor([
            [torch.cos(theta_y), 0, torch.sin(theta_y)],
            [0, 1, 0],
            [-torch.sin(theta_y), 0, torch.cos(theta_y)]
        ])

        Rz = torch.tensor([
            [torch.cos(theta_z), -torch.sin(theta_z), 0],
            [torch.sin(theta_z), torch.cos(theta_z), 0],
            [0, 0, 1]
        ])

        R = Rz @ Ry @ Rx
        rotated_points = points @ R.T
        return rotated_points
    

class RandomRotate3D(nn.Module):
    def __init__(self, degrees=(-180, 180)):
        super().__init__()
        self.degrees = degrees

    def forward(self, x, root_idx=0):
        # x shape: (T, J, 3)
        T, J, _ = x.shape
        
        # originize
        root_pos = x[:, root_idx:root_idx+1] # [T,1,3]
        x -= root_pos

        angle = torch.rand(1) * (self.degrees[1] - self.degrees[0]) + self.degrees[0]
        axis = torch.randn(3)
        axis = axis / torch.norm(axis)
        
        # Rodrigues' rotation formula
        K = torch.tensor([[0, -axis[2], axis[1]],
                          [axis[2], 0, -axis[0]],
                          [-axis[1], axis[0], 0]])
        rotation_matrix = torch.eye(3) + torch.sin(angle) * K + (1 - torch.cos(angle)) * torch.matmul(K, K)
        
        rotated_x = torch.matmul(x.view(-1, 3), rotation_matrix.T).view(T, J, 3)

        # de-originize
        rotated_x += root_pos

        return rotated_x


class RandomFlip3D(nn.Module):
    def __init__(self, p=1.):
        super().__init__()
        self.p = p

    def forward(self, x):
        # x shape: (T, J, 3)
        if torch.rand(1) < self.p:
            normal = torch.randn(3)
            normal = normal / torch.norm(normal)
            reflection_matrix = torch.eye(3) - 2 * torch.outer(normal, normal)
            return torch.matmul(x.view(-1, 3), reflection_matrix.T).view_as(x)
        return x
