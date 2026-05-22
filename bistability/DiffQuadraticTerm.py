  
import numpy as np
import torch

from .DiffEnergies import DiffEnergyTerm

from .scipy_to_torch_sparse import scipy_to_torch_sparse
class DiffQuadraticTerm(DiffEnergyTerm):
    def __init__(self, Q, b):
        self.Q = Q
        self.b = b
        
        
    def value(self, x, v, params):
        return 0.5 * x.T @ self.Q @ x + self.b.T @ x
        
    def torch_value(self, x, v, params):
        if not hasattr(self, 'Q_torch'):
            Q = scipy_to_torch_sparse(self.Q).to(x.device)
            self.Q_torch = Q
        if not hasattr(self, 'b_torch'):
            self.b_torch = torch.tensor(self.b, dtype=torch.float32, requires_grad=False).to(x.device)
        return 0.5 * x.T @ self.Q_torch @ x + self.b_torch.T @ x 
    
    def grad_x(self, x, v, params ):
        return self.Q @ x + self.b
        
    def hess_xx(self, x, v, params ):
        return self.Q
    
    
     # --- Reduced interface ---
    def supports_reduced(self):
        return True
    
    def precompute_reduced(self, U, x_bar, **kwargs):
        self.Q_red = np.array(U.T @ self.Q @ U)          # k x k, dense
        self.b_red = np.array(U.T @ (self.Q @ x_bar + self.b))  # k x 1
        # constant offset for energy (optional)
        self.E_offset = float(0.5 * x_bar.T @ self.Q @ x_bar + self.b.T @ x_bar)
    
    def reduced_value(self, z, zd, params):
        e = 0.5 * z.T @ self.Q_red @ z + self.b_red.T @ z + self.E_offset
        
        return e.item()
    
    def reduced_grad_x(self, z, zd, params):
        return self.Q_red @ z + self.b_red
    
  
    def reduced_hess_xx(self, z, zd, params)->np.ndarray:
        return self.Q_red
    
    