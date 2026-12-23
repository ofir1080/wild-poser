import torch
import torch.nn.functional as F
import pickle


def _add_noise_v1(x, noise_type='normal', params={'mean': 0., 'std': .15}, smooth_win=5):

    params['size'] = x.shape
    noise_fn = torch.normal
    
    x += noise_fn(**params).to(x)

    if smooth_win > 0:
        B, J, J = x.shape
        win_size = (torch.ones(1, 1, smooth_win) / smooth_win).to(x)
        x = x.permute(1, 2, 0).reshape(J*J, 1, B)
        x = F.conv1d(x, win_size, padding=smooth_win // 2)
        x = x.reshape(J, J, B).permute(2, 0, 1)

    return x


def _add_noise_v2(x):
    BT, J = x.shape[:2]
    for i in range(J):
        for j in range(J):
            if i >= j:
                continue
            gmm = GMMS[f'{i}_{j}']
            noise = torch.from_numpy(gmm.sample(BT)[0]).squeeze(1).to(x)
            x[:, i,j] += noise
            x[:, j,i] += noise
    return x


NOISE_FNS = {
    '_add_noise_v1': _add_noise_v1,
    '_add_noise_v2': _add_noise_v2,
}