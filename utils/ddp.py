import torch


def is_master_proc():
    """
    Determines if the current process is the master process.
    """
    if torch.distributed.is_initialized():
        return torch.distributed.get_rank() == 0
    else:
        return True
