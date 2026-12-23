from .ciholas_datatset import CiholasDataset
from .ranging_mocap import RangingMoCap
from .bvh_dataset import BVHDataset
from .deep_mds_dataset import Pretraining_DeepMDSDataset, Pretraining_DeepMDSDataset_Generator
from .nymeria_datatset import NymeriaDataset
from .amass_datatset import AMASSDataset
# from .uipdb_dataset import UIPBDataset
from .transforms import *
from torchvision.transforms import ToTensor


DATASETS = {
    'ciholas_dataset': CiholasDataset,
    'ranging_mocap': RangingMoCap,
    'generic_mocap': BVHDataset,
    'bvh_dataset': BVHDataset,
    'random_deep_mds_dataset': Pretraining_DeepMDSDataset,
    'random_deep_mds_dataset_generator': Pretraining_DeepMDSDataset_Generator,
    'nymeria_dataset': NymeriaDataset,
    'amass_dataset': AMASSDataset,
    'amass_no_tt_dataset': AMASSDataset,
    'dancedb_dataset': AMASSDataset,
    'amass_no_ddb_dataset': AMASSDataset,
    # 'uipb_dataset': UIPBDataset,
}


TRANSFORMS = {
    'to_tensor': ToTensor,
    # 'motion_scale': MotionRandomScale,
    # 'spine_to_origin': SpineToOrigin,
    # 'random_rotation': RandomRotation,
    'random_rotation': RandomRotate3D,
}


# ACCAD
accad_kp_map = {
    'LeftFoot': 19,
    'Sternum': 2,
    'RightFoot': 23,
    'Head': 5,
    'RightHand': 15,
    'LeftHand': 10,
}


# MPIPP
mpipp_kp_map = {
    'LeftFoot': 18,
    'Sternum': 1,
    'RightFoot': 14,
    'Head': 2,
    'RightHand': 13,
    'LeftHand': 6,
}

kp_lst = ['LeftFoot', 'Spine', 'RightFoot', 'Head', 'RightForeArm', 'LeftForeArm']


# TotalCapture
tt_kp_map = {
    'LeftFoot': 25,
    'Hips': 0,
    'RightFoot': 21,
    'Head': 6,
    'RightHand': 10,
    'LeftHand': 16,
}

class totalcapture_joints:
    sparse_joints = [
        # NOTE: RE-ORDERED BY AMASS TRAINING ORDER
        0,  # Pelvis
        15, # Head 
        21, # Left_Wrist
        20, # Right_Wrist
        8,  # Left_Ankle
        7,  # Right_Ankle
    ]
    hh_idx = {
        'head_idx': 3,
        'hips_idx': 0
    }

class amass_joints:
    joint_names = ['Pelvis', 'Left_Hip', 'Right_Hip', 'Spine1', 'Left_Knee', 'Right_Knee', 'Spine2', 'Left_Ankle', 'Right_Ankle', 'Spine3', 'Left_Foot', 'Right_Foot', 'Neck', 'Left_Collar', 'Right_Collar', 'Head', 'Left_Shoulder', 'Right_Shoulder', 'Left_Elbow', 'Right_Elbow', 'Left_Wrist', 'Right_Wrist', 'Left_Hand', 'Right_Hand']
    joint_map = {
        'Pelvis': 0,
        'Left_Hip': 1,
        'Right_Hip': 2,
        'Spine1': 3,
        'Left_Knee': 4,
        'Right_Knee': 5,
        'Spine2': 6,
        'Left_Ankle': 7,
        'Right_Ankle': 8,
        'Spine3': 9,
        'Left_Foot': 10,
        'Right_Foot': 11,
        'Neck': 12,
        'Left_Collar': 13,
        'Right_Collar': 14,
        'Head': 15,
        'Left_Shoulder': 16,
        'Right_Shoulder': 17,
        'Left_Elbow': 18,
        'Right_Elbow': 19,
        'Left_Wrist': 20,
        'Right_Wrist': 21,
        'Left_Hand': 22,
        'Right_Hand': 23
    }
    rigid_relations = [(0, 1), (0, 2), (0, 3), (1, 4), (2, 5), (3, 6), (4, 7), (5, 8), (6, 9), (7, 10), (8, 11), (9, 12), (9, 13), (9, 14), (12, 15), (13, 16), (14, 17), (16, 18), (17, 19), (18, 20), (19, 21), (20, 22), (21, 23)]
    normalized_bones_length = [0.2113, 0.2074, 0.1948, 0.6506, 0.6644, 0.2492, 0.6858, 0.6848, 0.1061, 0.2303, 0.2309, 0.3969, 0.2673, 0.2673, 0.1392, 0.1694, 0.1777, 0.4553, 0.4441, 0.4241, 0.4376, 0.1459, 0.1459]
    parents = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
    all_joints = list(range(24))
    sparse_joints = [
        0, # Pelvis
        15, # Head
        # 20, # Left_Wrist
        # 21, # Right_Wrist
        # 7, # Left_Ankle (toe)
        # 8  # Right_Ankle (toe)
        22, # Left_Hand
        23, # Right_Hand
        10, # Left_Foot (toe)
        11 # Right_Foot (toe)
    ]
    sparse_joints_knees = [
        0, # Pelvis
        15, # Head
        22, # Left_Hand
        23, # Right_Hand
        4,  # Left_Knee
        5,  # Right_Knee
    ]

    hh_idx = {
        'head_idx': 15,
        'hips_idx': 0
    }
    reduced_joints = [1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 22, 23]


class nymeria_joints:
    joints_names = ['Pelvis', 'L5', 'L3', 'T12', 'T8', 'Neck', 'Head', 'Right_Shoulder', 'Right_Upper_Arm', 'Right_Forearm', 'Right_Hand', 'Left_Shoulder', 'Left_Upper_Arm', 'Left_Forearm', 'Left_Hand', 'Right_Upper_Leg', 'Right_Lower_Leg', 'Right_Foot', 'Right_Toe', 'Left_Upper_Leg', 'Left_Lower_Leg', 'Left_Foot', 'Left_Toe']
    joint_map = {
        'Pelvis': 0,
        'L5': 1,
        'L3': 2,
        'T12': 3,
        'T8': 4,
        'Neck': 5,
        'Head': 6,
        'Right_Shoulder': 7,
        'Right_Upper_Arm': 8,
        'Right_Forearm': 9,
        'Right_Hand': 10,
        'Left_Shoulder': 11,
        'Left_Upper_Arm': 12,
        'Left_Forearm': 13,
        'Left_Hand': 14,
        'Right_Upper_Leg': 15,
        'Right_Lower_Leg': 16,
        'Right_Foot': 17,
        'Right_Toe': 18,
        'Left_Upper_Leg': 19,
        'Left_Lower_Leg': 20,
        'Left_Foot': 21,
        'Left_Toe': 22,
    }
    rigid_relations = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 5),
        (5, 6),
        (4, 7),
        (7, 8),
        (8, 9),
        (9, 10),
        (4, 11),
        (11, 12),
        (12, 13),
        (13, 14),
        (0, 15),
        (15, 16),
        (16, 17),
        (17, 18),
        (0, 19),
        (19, 20),
        (20, 21),
        (21, 22)
    ]
    parents = [-1, 0, 1, 2, 3, 4, 5, 4, 7, 8, 9, 4, 11, 12, 13, 0, 15, 16, 17, 0, 19, 20, 21]
    all_joints = list(range(23))
    sparse_joints = [21, 0, 17, 6, 10, 14]
    reduced_joints = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22]


class smpl_joints:
    joint_map = {
        'Pelvis': 0,
        'Left hip': 1,
        'Right hip': 2,
        'Spine1': 3,
        'Left knee': 4,
        'Right knee': 5,
        'Spine2': 6,
        'Left ankle': 7,
        'Right ankle': 8,
        'Spine3': 9,
        'Left foot': 10,
        'Right foot': 11,
        'Neck': 12,
        'Left collar': 13,
        'Right collar': 14,
        'Head': 15,
        'Left shoulder': 16,
        'Right shoulder': 17,
        'Left elbow': 18,
        'Right elbow': 19,
        'Left wrist': 20,
        'Right wrist': 21,
        'Left hand': 22,
        'Right hand': 23,
    }
    parents = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]

tt_joints_to_remove = [0, 2, 3, 4, 5, 7, 8, 9, 11, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 26]


class madb_joints:
    joint_map = {
        'o': 0,
        'x': 1,
        'y': 2,
        'Pelvis': 3,
        'Head': 4,
        'Left_Hand': 5,
        'Right_Hand': 6,
        'Left_Foot': 7,
        'Right_Foot': 8,
        }
    amass_mapping = [3, 4, 5, 6, 7, 8, 0, 1, 2]
