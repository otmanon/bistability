import numpy as np
import scipy as sp
from .ModelParameters import Parameters, Param
from enum import Enum
from typing import List
from .scipy_to_torch_sparse import scipy_to_torch_sparse
import simkit as sk


class DiffEnergyTerm():
    def value(self, x, v, params : Parameters):
        return None
    
    
    """ Same as above, but x and v are torch tensors, as is eveerything in params dict""" 
    def torch_value(self, x, v, params : Parameters) -> float|None:
        
        return None
    
    def grad_x(self, x, v, params : Parameters) -> np.ndarray|None: 
        return None
    
    def grad_v(self, x, v, params : Parameters) -> np.ndarray|None:
        return None
    
    def hess_xx(self, x, v, params : Parameters) -> sp.sparse.csr_matrix|None:
        return None
    
    def hess_xv(self, x, v, params : Parameters) -> sp.sparse.csr_matrix|None:
        return None
    
    def hess_vx(self, x, v, params : Parameters) -> sp.sparse.csr_matrix|None:
        return None
    
    def hess_vv(self, x, v, params : Parameters) -> sp.sparse.csr_matrix|None:
        return None
    
    def grad_x_prev(self, x, v, params : Parameters) -> np.ndarray|None:
        return None
    
    def grad_v_prev(self, x, v, params : Parameters) -> np.ndarray|None:
        return None
    

    def hess_x_xprev(self, x, v, params : Parameters) -> sp.sparse.csc_matrix|None:
        return None
    
    def hess_x_vprev(self, x, v, params : Parameters) -> sp.sparse.csc_matrix|None:
        return None
    
    def hess_xparams(self, x, v, params : Parameters) -> sp.sparse.csc_matrix|None:
        return None
    
    def hess_vparams(self, x, v, params : Parameters) -> sp.sparse.csc_matrix|None:
        return None
    
    def per_timestep_precomp(self, x, v, t, params):
        return
    
    
    
    def supports_reduced(self)->bool:
        """Override to return True if this term can precompute reduced quantities."""
        return False
    
    def precompute_reduced(self, U, x_bar, **kwargs):
        """Called once at setup. Store reduced matrices."""
        pass
    
    def reduced_value(self, z, zd, params)->float|None:
        """Energy evaluated directly in reduced coords. Return None to fall back."""
        return None
    
    def reduced_grad_x(self, z, zd, params)->np.ndarray|None:
        """Reduced gradient. Return None to fall back to U^T @ grad_x(Uz+x_bar)."""
        return None
    
    def reduced_hess_xx(self, z, zd, params)->np.ndarray|None:
        """Reduced Hessian. Return None to fall back to U^T @ H @ U."""
        return None
    
    def reduced_hess_xv(self, z, zd, params)->np.ndarray|None:
        """Reduced Hessian. Return None to fall back to U^T @ H @ U."""
        return None
    
    def reduced_hess_vx(self, z, zd, params)->np.ndarray|None:
        """Reduced Hessian. Return None to fall back to U^T @ H @ U."""
        return None
    
    def reduced_hess_vv(self, z, zd, params)->np.ndarray|None:
        """Reduced Hessian. Return None to fall back to U^T @ H @ U."""
        return None
    
    def reduced_grad_x_prev(self, z, zd, params)->np.ndarray|None:
        """Reduced gradient. Return None to fall back to U^T @ grad_x(Uz+x_bar)."""
        return None
    
    def reduced_grad_v_prev(self, z, zd, params)->np.ndarray|None:
        """Reduced gradient. Return None to fall back to U^T @ grad_x(Uz+x_bar)."""
        return None
    
    def reduced_hess_x_xprev(self, z, zd, params)->np.ndarray|None:
        """Reduced Hessian. Return None to fall back to U^T @ H @ U."""
        return None
    
    def reduced_hess_x_vprev(self, z, zd, params)->np.ndarray|None:
        """Reduced Hessian. Return None to fall back to U^T @ H @ U."""
        return None
    
    def reduced_hess_vparams(self, z, zd, params)->np.ndarray|None:
        """Reduced Hessian. Return None to fall back to U^T @ H @ U."""
        return None
    
    def reduced_hess_xparams(self, z, zd, params)->np.ndarray|None:
        return None
    
    
    