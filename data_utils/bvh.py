import numpy as np
import pymotion.rotations.quat_torch as Q
import pymotion.rotations.dual_quat_torch as DQ
import torch


SPARSE_JOINTS = ["Head", "Spine", "LeftHand", "RightHand", "LeftFoot", "RightFoot"]
