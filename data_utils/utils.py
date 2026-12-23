import torch
from scipy.spatial.distance import pdist, squareform
import sys
import pymotion.rotations.quat_torch as Q
import pymotion.rotations.dual_quat_torch as DQ

MAX_INT = sys.maxsize


def get_dist_mats_torch(pos):
    pos_expanded_1 = pos.unsqueeze(3)
    pos_expanded_2 = pos.unsqueeze(2)
    squared_diff = (pos_expanded_1 - pos_expanded_2) ** 2
    pairwise_distances_squared = squared_diff.sum(dim=-1)
    pairwise_distances = torch.sqrt(pairwise_distances_squared)
    return pairwise_distances


def get_orientation_from_pos(points):
    x, y, z = points[..., 0], points[..., 1], points[..., 2]
    pitch = torch.arctan2(-z, torch.sqrt(x**2 + y**2)) # y
    yaw = torch.arctan2(y, x) # z
    roll = torch.zeros_like(pitch) # x (iirelevant for now because its points)
    return roll, pitch, yaw


def align_rotation(points, orientations):
    B, J, _ = orientations.shape
    orientations = orientations.reshape(-1, 3)
    points = points.reshape(-1, 3)
    roll, pitch, yaw = orientations[:, 0], orientations[:, 1], orientations[:, 2]

    cos_yaw = torch.cos(yaw)
    sin_yaw = torch.sin(yaw)
    cos_pitch = torch.cos(pitch)
    sin_pitch = torch.sin(pitch)
    cos_roll = torch.cos(roll)
    sin_roll = torch.sin(roll)

    R_yaw = torch.stack([
        torch.stack([cos_yaw, -sin_yaw, torch.zeros_like(yaw)], dim=1),
        torch.stack([sin_yaw, cos_yaw, torch.zeros_like(yaw)], dim=1),
        torch.stack([torch.zeros_like(yaw), torch.zeros_like(yaw), torch.ones_like(yaw)], dim=1)
    ], dim=1)

    R_pitch = torch.stack([
        torch.stack([cos_pitch, torch.zeros_like(pitch), sin_pitch], dim=1),
        torch.stack([torch.zeros_like(pitch), torch.ones_like(pitch), torch.zeros_like(pitch)], dim=1),
        torch.stack([-sin_pitch, torch.zeros_like(pitch), cos_pitch], dim=1)
    ], dim=1)

    R_roll = torch.stack([
        torch.stack([torch.ones_like(roll), torch.zeros_like(roll), torch.zeros_like(roll)], dim=1),
        torch.stack([torch.zeros_like(roll), cos_roll, -sin_roll], dim=1),
        torch.stack([torch.zeros_like(roll), sin_roll, cos_roll], dim=1)
    ], dim=1)

    R = torch.matmul(torch.matmul(R_yaw, R_pitch), R_roll)  # [B, 3, 3]
    return torch.bmm(R, points.unsqueeze(-1)).reshape(B, J, 3)


def hh_normalize(pointsets, head_idx=1, hips_idx=0):
    """
    Normalize pointset sequences so that the mean head-hips distance is 1.
    
    Args:
    pointsets (torch.Tensor): Input tensor of shape (B, J, 3) where:
        B is the batch size
        J is the number of joints
        3 represents the x, y, z coordinates
    
    Returns:
    torch.Tensor: Normalized pointsets of the same shape as input
    """
    head = pointsets[:, head_idx, :]  # Shape: (B, 3)
    hips = pointsets[:, hips_idx, :]  # Shape: (B, 3)
    
    head_hips_distance = torch.norm(head - hips, dim=1)  # Shape: (B,)
    mean_distance = torch.mean(head_hips_distance)

    scale_factor = 1.0 / mean_distance
    normalized_pointsets = pointsets * scale_factor
    return normalized_pointsets, scale_factor


def _vector_to_quaternion(vector):
    """Convert a 3D vector to a rotation quaternion (simplified method)"""
    v = vector / (torch.norm(vector) + 1e-8)  # Add small epsilon to avoid division by zero
    angle = torch.acos(torch.clamp(v[2], -1.0, 1.0))
    axis = torch.tensor([-v[1], v[0], 0.0], device=vector.device)
    axis_norm = torch.norm(axis)
    axis = axis / (axis_norm + 1e-8) if axis_norm > 1e-8 else torch.tensor([1.0, 0.0, 0.0], device=vector.device)
    return torch.cat([torch.cos(angle/2).unsqueeze(0), torch.sin(angle/2) * axis])


def _create_dual_quaternion(rotation, translation):
    """Create a dual quaternion from rotation quaternion and translation vector"""
    real_part = rotation
    dual_part = 0.5 * torch.cat([torch.zeros(1, device=translation.device), translation]) * rotation
    return torch.cat((real_part, dual_part))


# Function to convert a tensor of shape T x J x 3 to root-centered dual quaternions
def poses_to_dual_quaternions(poses, root_idx):
    # poses: Tensor of shape T x J x 3
    T, J, _ = poses.shape
    
    # Extract the root position (assumed to be the first joint)
    root_positions = poses[:, root_idx, :]  # Shape: T x 3
    
    # Center poses around the root joint
    centered_poses = poses - root_positions[:, None, :]  # Broadcast root positions
    
    # Convert to dual quaternions (for simplicity, this example uses translation only)
    # Quaternion: [w, x, y, z], Dual part [0, tx/2, ty/2, tz/2]
    real_part = torch.tensor([1, 0, 0, 0], dtype=torch.float32).repeat(T, J, 1)  # Identity quaternion (no rotation)
    dual_part = torch.cat((torch.zeros(T, J, 1), centered_poses / 2), dim=-1)  # Translation as a dual quaternion

    # Combine real and dual parts into dual quaternion (shape: T x J x 8)
    dual_quaternions = torch.cat((real_part, dual_part), dim=-1)
    
    return dual_quaternions


# Function to convert dual quaternions back to a tensor of shape T x J x 3
def dual_quaternions_to_poses(dual_quaternions, root_idx):
    # dual_quaternions: Tensor of shape T x J x 8
    T, J, _ = dual_quaternions.shape
    
    # Extract the dual part (translation component)
    dual_part = dual_quaternions[:, :, 4:]  # Shape: T x J x 4
    
    # The translation vector is 2 * [tx/2, ty/2, tz/2] (ignore first component)
    translations = 2 * dual_part[:, :, 1:]  # Shape: T x J x 3
    
    # Add the root joint's position back to the translation
    root_positions = translations[:, root_idx, :]  # Shape: T x 3
    absolute_positions = translations + root_positions[:, None, :]  # Broadcast to all joints
    
    return absolute_positions


def get_quaternions_translations(points, root_idx=1):
    """
    Calculate quaternions and translations from a root joint to each other joint 
    in a batched sequence of 3D point sets.
    
    Args:
    points: Torch tensor of shape (batch_size, num_joints, 3)
    root_idx: Index of the root joint (default: 0)
    
    Returns:
    quaternions: Torch tensor of shape (batch_size, num_joints, 4)
    translations: Torch tensor of shape (batch_size, num_joints, 3)
    """
    batch_size, num_joints, _ = points.shape
    device = points.device

    # Calculate vectors from root to each joint (these are our translations)
    root_points = points[:, root_idx:root_idx+1, :]  # Shape: (batch_size, 1, 3)
    translations = points - root_points  # Shape: (batch_size, num_joints, 3)

    # Normalize vectors for rotation calculation
    vectors_norm = torch.norm(translations, dim=2, keepdim=True)
    vectors_normalized = translations / (vectors_norm + 1e-8)  # Add small epsilon to avoid division by zero

    # Define the initial direction (e.g., [1, 0, 0])
    initial_direction = torch.tensor([1.0, 0.0, 0.0], device=device).expand(batch_size, num_joints, 3)
    initial_direction
    
    # Calculate rotation axis
    rotation_axis = torch.cross(initial_direction, vectors_normalized, dim=2)
    rotation_axis_norm = torch.norm(rotation_axis, dim=2, keepdim=True)
    rotation_axis_normalized = rotation_axis / (rotation_axis_norm + 1e-8)

    # Calculate rotation angle
    cos_angle = torch.sum(initial_direction * vectors_normalized, dim=2, keepdim=True)
    # cos_angle[:, root_idx] = 0.  
    angle = torch.acos(torch.clamp(cos_angle, -1.0, 1.0))

    # Calculate quaternions
    qw = torch.cos(angle / 2)
    qxyz = rotation_axis_normalized * torch.sin(angle / 2)
    quaternions = torch.cat([qxyz, -qw], dim=2)
    quaternions[:, root_idx] = torch.tensor([1,0,0,0]) # -->>> to make root joint identity quaternion

    # Normalize quaternions
    quaternions = quaternions / torch.norm(quaternions, dim=2, keepdim=True)
    # translations[...,:2] *= -1
    return quaternions, translations


def get_world_pos_from_dual_quat(dquats, root_idx=0, zero_centered=False):
    """
    Compute the global positions of the joints from the dual quaternions
    --
        :param dquats: list of dual quaternions
        :param hierarchy: dict of joint hierarchy
    --
    :return: list of global joint positions
    """
    num_kp = dquats.shape[1]
    hierarchy = {root_idx: list(range(num_kp))} # -> they were all my sons
    global_positions = [0.] * num_kp

    def compute_joint_position_quaternions(joint_idx, parent_dq):

        # Split translation and rotation
        parent_qr, parent_qd = parent_dq[:, 0:4], parent_dq[:, 4:]

        local_dq = dquats[:, joint_idx]
        local_qr, local_qd = local_dq[:, 0:4], local_dq[:, 4:]

        # Compute global rotation by combining with parent rotation
        global_qr = Q.mul(parent_qr, local_qr)
        global_qd = Q.mul(parent_qr, local_qd) + Q.mul(parent_qd, local_qr)
        global_dq = torch.cat((global_qr, global_qd), dim=-1)

        # The global position is the translation part of the dual quaternion
        global_position = DQ.to_rotation_translation(global_dq)[1]
        global_positions[joint_idx] = global_position
        
        if joint_idx not in hierarchy:
            # if a leaf, done
            return

        # Compute for children
        for child in hierarchy[joint_idx]:
            if child == root_idx:
                continue
            if zero_centered and joint_idx == root_idx:
                global_dq = parent_dq
            compute_joint_position_quaternions(child, local_dq)

    seq_len = len(dquats)
    # DFS, start from the root
    compute_joint_position_quaternions(root_idx,
                                        parent_dq=torch.tensor([1, 0, 0, 0, 0, 0, 0, 0], device=dquats.device).repeat(seq_len, 1))

    return torch.stack(global_positions, 0).permute(1, 0, 2)
