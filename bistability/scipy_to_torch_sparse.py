import scipy as sp
import torch
import numpy as np
def scipy_to_torch_sparse(Je, *, device=None, dtype=None):
    """
    Je: any scipy.sparse matrix (csr/csc/coo/...)
    returns: torch.sparse_coo_tensor (coalesced)
    """
    if not sp.sparse.issparse(Je):
        raise TypeError("Je must be a scipy.sparse matrix")

    Je = Je.tocoo(copy=False)

    indices = np.vstack((Je.row, Je.col)).astype(np.int64, copy=False)
    values = Je.data

    t_indices = torch.from_numpy(indices)
    t_values = torch.from_numpy(values)

    if dtype is not None:
        t_values = t_values.to(dtype)
    if device is not None:
        t_indices = t_indices.to(device)
        t_values = t_values.to(device)

    return torch.sparse_coo_tensor(
        t_indices, t_values, size=Je.shape, device=device, dtype=torch.float32
    ).coalesce()