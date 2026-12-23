import os
import tarfile
import numpy as np
import torch
from tqdm import tqdm
from smplx import SMPL
import glob

# Directory holding the downloaded AMASS *.tar.bz2 archives. Extracted files go to
# <AMASS_DIR>/extracted and the processed joints to <AMASS_DIR>/processed
# (point WIP_DATA_ROOT/AMASS at it, or pass AMASS_DIR in the environment).
AMASS_DIR = os.environ.get('AMASS_DIR', os.path.join(os.environ.get('WIP_DATA_ROOT', 'data'), 'AMASS'))
# SMPL model file (e.g. basicModel_f_lbs_10_207_0_v1.0.0.pkl, downloaded from https://smpl.is.tue.mpg.de/)
SMPLX_MODEL_PATH = os.environ.get('SMPL_MODEL_PATH', "basicModel_f_lbs_10_207_0_v1.0.0.pkl")
num_betas = 16

smpl_model = SMPL(model_path=SMPLX_MODEL_PATH, gender='neutral', num_betas=num_betas)

def extract_tar_bz2(file_path, extract_dir):
    with tarfile.open(file_path, "r:bz2") as tar:
        tar.extractall(path=extract_dir)

def process_npz_and_save(npz_file_path):
    amass_data = np.load(npz_file_path)
    betas = torch.tensor(amass_data['betas'][:10], dtype=torch.float32)
    pose = torch.tensor(amass_data['poses'], dtype=torch.float32)
    trans = torch.tensor(amass_data['trans'], dtype=torch.float32)
    betas = betas.unsqueeze(0).repeat(pose.shape[0], 1)
    global_orient = pose[:, :3]
    body_pose = pose[:, 3:72]
    output = smpl_model(
        betas=betas,
        global_orient=global_orient,
        body_pose=body_pose,
        transl=trans
    )
    joints = output.joints[:, :24]
    filename = f'{AMASS_DIR}/processed/{npz_file_path.replace("/", "_")[:-4]}.npy'
    np.save(filename, joints)
    print(f'Saved {filename}')

def iterate_directory(dir_path):
    for filename in glob.glob(f'{dir_path}/*'):
        if filename.endswith(".npz"):
            try:
                if not os.path.exists(f'{AMASS_DIR}/processed/{filename.replace("/", "_")[:-4]}.npy'):
                    process_npz_and_save(filename)
            except Exception as e:
                with open('std.err', 'a') as f:
                    f.write(f'{filename, e}\n')
        elif os.path.isdir(filename):
            iterate_directory(filename)

if __name__ == '__main__':
    os.makedirs(f'{AMASS_DIR}/processed', exist_ok=True)
    for filename in os.listdir(AMASS_DIR):
        if filename.endswith(".tar.bz2"):
            file_path = os.path.join(AMASS_DIR, filename)
            print(f"Extracting {filename}")
            extract_dir = os.path.join(AMASS_DIR, 'extracted', filename[:-8])
            os.makedirs(extract_dir, exist_ok=True)
            extract_tar_bz2(file_path, extract_dir)
    iterate_directory(f'{AMASS_DIR}/extracted')
