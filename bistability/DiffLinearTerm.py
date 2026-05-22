
import torch
import numpy as np

from .DiffEnergies import DiffEnergyTerm
class DiffLinearTerm(DiffEnergyTerm):
    def __init__(self, b):
        self.b = b
        
    def value(self, x, v, params):
        return self.b.T @ x
        
    def torch_value(self, x, v, params):
        # if it doesn't exist yet, create a running list of 
        # torch tensors for b
        
        if not hasattr(self, 'b_torch'):
            self.b_torch = torch.tensor(self.b, dtype=torch.float32, requires_grad=False).to(x.device)
        return self.b_torch.T @ x
    
    
    def grad_x(self, x, v, params):
        return self.b
    
    
    def supports_reduced(self):
        return True
    
    def precompute_reduced(self, U, x_bar, **kwargs):
        self.b_red = np.array(U.T @ self.b)  # k x 1
        self.E_offset = float(self.b.T @ x_bar)
    
    def reduced_value(self, z, zd, params):
        return self.b_red.T @ z + self.E_offset
    
 
    def reduced_grad_x(self, z, zd, params):
        return self.b_red
    

    # def reduced_hess_xx(self, z, zd, params)->np.ndarray:

        


