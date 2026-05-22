from .DiffEnergies import DiffEnergyTerm
import numpy as np
import scipy as sp
import simkit as sk



import numpy as np
from .scipy_to_torch_sparse import scipy_to_torch_sparse
    
# =============================================================================
# MASS SPRING TERM - Receives flat params dict
# =============================================================================
import torch
class DiffVolumeNeohookeanTerm(DiffEnergyTerm):

    
    def __init__(self, X, F, mu, lam, vol, project_psd=True, projection_method='proj'):
        self.X = X
        self.F = F
        self.mu = mu
        self.lam = lam
        self.vol = vol
        self.dim = X.shape[1]
        self.Je = sk.deformation_jacobian(X, F)
        
        self.project_psd = project_psd
        self.projection_method = projection_method
    
    def value(self, x, v, params):
        F = (self.Je @ x).reshape(-1, self.dim, self.dim)
        e = sk.energies.neo_hookean_energy_F(F, self.mu, self.lam, self.vol)
        return e
    
    
    def torch_value(self, x, v, params):
        if not hasattr(self, 'Je_torch'):
            # create a sparse tensor for Je
            self.Je_torch = scipy_to_torch_sparse(self.Je).to(x.device)
        if not hasattr(self, 'mu_torch'):
            self.mu_torch = torch.tensor(self.mu, requires_grad=False, dtype=torch.float32).to(x.device)
        if not hasattr(self, 'lam_torch'):
            self.lam_torch = torch.tensor(self.lam, requires_grad=False, dtype=torch.float32).to(x.device)
        if not hasattr(self, 'vol_torch'):
            self.vol_torch = torch.tensor(self.vol, requires_grad=False, dtype=torch.float32).to(x.device)
        F = (self.Je_torch @ x).reshape(-1, self.dim, self.dim)
        e = sk.energies.neo_hookean_energy_F_torch(F, self.mu_torch, self.lam_torch, self.vol_torch)
        return e
    
    
    def grad_x(self, x, v, params):
        F = (self.Je @ x).reshape(-1, self.dim, self.dim)
        dedF = sk.energies.neo_hookean_gradient_dF(F, self.mu, self.lam, self.vol)
        g = self.Je.T @ dedF.reshape(-1, 1)
        return g
    
    def hess_xx(self, x, v, params):
        F = (self.Je @ x).reshape(-1, self.dim, self.dim)
        d2edF2 = sk.energies.neo_hookean_hessian_d2F(F, self.mu, self.lam, self.vol)
        
        if self.project_psd:
            d2edF2 = sk.psd_project(d2edF2, method=self.projection_method)
        
        # eval = np.linalg.eigvals(d2edF2)
        Q = sp.sparse.block_diag(d2edF2)
        return self.Je.T @ Q @ self.Je
    
    def supports_reduced(self):
        return True
    
    def precompute_reduced(self, U, x_bar, **kwargs):
        """
        Expected kwargs:
            cubature_indices: (m,) array of element indices for cubature
            cubature_weights: (m,) array of cubature weights
        If not provided, uses all elements with original weights (no speedup,
        but still precomputes Je_U for reduced gradient/hessian projection).
        """
        cubature_indices = kwargs.get('cubature_indices', None)
        cubature_weights = kwargs.get('cubature_weights', None)
        
        if cubature_indices is not None:
            self.cub_idx = cubature_indices
            self.cub_weights = cubature_weights
            
            # Subsampled material params
            self.mu_cub = self.mu[cubature_indices]
            self.lam_cub = self.lam[cubature_indices]
            self.vol_cub = cubature_weights
            
            # Subsampled deformation jacobian rows
            d = self.dim
            row_idx = np.concatenate([
                np.arange(i * d * d, (i + 1) * d * d) for i in cubature_indices
            ])
            self.Je_cub = self.Je[row_idx, :]
        else:
            # No cubature: use all elements
            self.cub_idx = np.arange(self.F.shape[0])
            self.cub_weights = np.ones(self.F.shape[0])
            self.mu_cub = self.mu
            self.lam_cub = self.lam
            self.vol_cub = self.vol
            self.Je_cub = self.Je
        
        # Precompute Je @ U for the cubature elements (sparse @ dense -> dense)
        self.Je_U = self.Je_cub @ U
        # Precompute Je @ x_bar for cubature elements
        self.Je_xbar = (self.Je_cub @ x_bar).ravel()
        
        self.U = U
        self.x_bar = x_bar
    
    def _cubature_F(self, z):
        """Deformation gradient at cubature elements from reduced coords."""
        Fvec = self.Je_U @ z + self.Je_xbar.reshape(-1, 1)
        return Fvec.reshape(-1, self.dim, self.dim)
    
    def reduced_value(self, z, zd, params):
        F = self._cubature_F(z)
        # Per-element energies, reweighted by cubature
        e = sk.energies.neo_hookean_energy_F(
            F, self.mu_cub, self.lam_cub, self.vol_cub
        )
        # If cubature, apply weights (energy is already a scalar sum,
        # so we need per-element version)
        # TODO: if neo_hookean_energy_F returns a scalar, you may need
        # a per-element variant here for proper cubature weighting
        return e.item()
    
    def reduced_grad_x(self, z, zd, params):
        F = self._cubature_F(z)
        dedF = sk.energies.neo_hookean_gradient_dF(
            F, self.mu_cub, self.lam_cub, self.vol_cub
        )
        # Je_U^T @ dedF  (k x 1)
        return self.Je_U.T @ dedF.reshape(-1, 1)
    
    def reduced_hess_xx(self, z, zd, params):
        F = self._cubature_F(z)
        d2edF2 = sk.energies.neo_hookean_hessian_d2F(
            F, self.mu_cub, self.lam_cub, self.vol_cub
        )
        Q = sp.sparse.block_diag(d2edF2)
        # Je_U^T @ Q @ Je_U  (k x k, dense)
        return np.array(self.Je_U.T @ Q @ self.Je_U)