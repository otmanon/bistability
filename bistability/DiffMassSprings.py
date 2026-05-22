from .DiffEnergies import DiffEnergyTerm
import numpy as np
import scipy as sp
import simkit as sk


# =============================================================================
# MASS SPRING TERM - Receives flat params dict
# =============================================================================

class DiffMassSpringTerm(DiffEnergyTerm):
    SUPPORTED_PARAMS = ["l0"]
    
    def __init__(self, X, E, ym=None, l0=None, th=None, project_psd=True):
        self.X = X
        self.E = E
        self.dim = X.shape[1]
        self.J = sk.edge_displacement_jacobian(X, E)
        self.Je = sp.sparse.kron(self.J, sp.sparse.identity(self.dim))
 
        
        if ym is None:
            ym = np.ones((E.shape[0], 1)) * 1.0
            
        if l0 is None:
            l0 = sk.edge_lengths(X, E).reshape(-1, 1)
            
        if th is None:
            th = np.ones((E.shape[0], 1)) * 1.0
            
        assert ym.shape == (E.shape[0], 1), f"ym should be shape {(E.shape[0], 1)}, got {ym.shape}"
        assert l0.shape == (E.shape[0], 1), f"l0 should be shape {(E.shape[0], 1)}, got {l0.shape}"
        assert th.shape == (E.shape[0], 1), f"th should be shape {(E.shape[0], 1)}, got {th.shape}"
        self.ym = ym
        self.project_psd = project_psd
        self.l0 = l0
        self.th = th
        self.vol = l0 * th
    def process_params(self, params):
        if 'ym' in params:
            ym = params['ym']
        else:
            ym = self.ym
        if 'l0' in params:
            l0 = params['l0']
        else:
            l0 = self.l0
        return ym, l0
    
    def value(self, x, v, params):
        """params = {'ym': array, 'l0': array, 'vol0': array, ...}"""
        d = (self.Je @ x).reshape(-1, self.dim)
        
        ym, l0 = self.process_params(params)
        
        e_density = sk.energies.mass_springs_energy_element_d(d, ym, l0)
        e = (e_density * self.vol).sum()
        return e
    
    def grad_x(self, x, v, params):
        d = (self.Je @ x).reshape(-1, self.dim)
        ym, l0 = self.process_params(params)
        dedd = sk.energies.mass_springs_gradient_element_d(d, ym, l0)
        dedd = dedd * self.vol.reshape(-1, 1)
        return self.Je.T @ (dedd.reshape(-1, 1) )
    
    def hess_xx(self, x, v, params):
        ym, l0 = self.process_params(params)
        d = (self.Je @ x).reshape(-1, self.dim)
        
        dedd = sk.energies.mass_springs_hessian_element_d(d, ym, l0)
        
        if self.project_psd:
            dedd = sk.psd_project(dedd)
        dedd = dedd * self.vol.reshape(-1, 1, 1)
        Q = sp.sparse.block_diag(dedd)
        return self.Je.T @ Q @ self.Je
    
    # def hess_xparams(self, x, v, params):
    #     d = (self.Je @ x).reshape(-1, self.dim)
    #     res = {}
        
    #     if 'l0' in self.SUPPORTED_PARAMS:
    #         d2E_dddl0 = sk.energies.mass_springs_hessian_dddl0(d, params['ym'], params['vol0'], params['l0'])
    #         res['l0'] = self.Je.T @ d2E_dddl0.reshape(-1, 1)
        
    #     return res
    
    
    def hess_vparams(self, x, v, params):
        res = {}
        if 'l0' in self.SUPPORTED_PARAMS:
            res['l0'] = np.zeros((x.shape[0], params['l0'].shape[0]))
        return res


    def hess_xparams(self, x, v, params):
        d = (self.Je @ x).reshape(-1, self.dim)
        res = {}
        ym, l0 = self.process_params(params)
        if 'l0' in self.SUPPORTED_PARAMS:
            n_edges = self.E.shape[0]
            d2E_dddl0 = sk.energies.mass_springs_hessian_dddl0(
                d, ym, l0, l0
            )
            # d2E_dddl0 is per-edge: shape (n_edges * dim,) or (n_edges, dim)
            # Build block-diagonal so each edge's derivative maps to its own column
            d2E_dddl0 = d2E_dddl0.reshape(n_edges, self.dim)
            # Create sparse (n_edges*dim, n_edges) matrix: each column j has entries for edge j
            cols = np.repeat(np.arange(n_edges), self.dim)
            rows = np.arange(n_edges * self.dim)
            data = d2E_dddl0.flatten()
            D = sp.sparse.csc_matrix((data, (rows, cols)), shape=(n_edges * self.dim, n_edges))
            
            res['l0'] = self.Je.T @ D  # (n_dofs, n_edges)
        
        return res
    
    def supports_reduced(self):
        return True
    
    def precompute_reduced(self, U, x_bar, **kwargs):
        self.Je_U = self.Je @ U
        self.Je_xbar = self.Je @ x_bar
        
    
    def reduced_value(self, z, zd, params):
        d = (self.Je_U @ z + self.Je_xbar).reshape(-1, self.dim)
        ym, l0 = self.process_params(params)
        e = sk.energies.mass_springs_energy_d(d, ym, l0, l0)
        return np.sum(e)
    
    def reduced_grad_x(self, z, zd, params):
        d = (self.Je_U @ z + self.Je_xbar).reshape(-1, self.dim)
        ym, l0 = self.process_params(params)
        dedd = sk.energies.mass_springs_gradient_dd(d, ym, l0, l0)
        return self.Je_U.T @ dedd.reshape(-1, 1)
    
    def reduced_hess_xx(self, z, zd, params):
        d = (self.Je_U @ z + self.Je_xbar).reshape(-1, self.dim)
        ym, l0 = self.process_params(params)
        dedd = sk.energies.mass_springs_hessian_dd(d, ym, l0, l0)
        Q = sp.sparse.block_diag(dedd)
        return self.Je_U.T @ Q @ self.Je_U
    
    def reduced_hess_xparams(self, z, zd, params):
        d = (self.Je_U @ z + self.Je_xbar).reshape(-1, self.dim)
        res = {}
        ym, l0 = self.process_params(params)
        if 'l0' in self.SUPPORTED_PARAMS:
            n_edges = self.E.shape[0]
            d2E_dddl0 = sk.energies.mass_springs_hessian_dddl0(
                d, ym, l0, l0
            )
            d2E_dddl0 = d2E_dddl0.reshape(n_edges, self.dim)
            cols = np.repeat(np.arange(n_edges), self.dim)
            rows = np.arange(n_edges * self.dim)
            data = d2E_dddl0.flatten()
            D = sp.sparse.csc_matrix((data, (rows, cols)), shape=(n_edges * self.dim, n_edges))
            res['l0'] = self.Je_U.T @ D  # (k, n_edges)
        return res
    
    
    def reduced_hess_vparams(self, z, zd, params):
        res = {}
        if 'l0' in self.SUPPORTED_PARAMS:
            ym, l0 = self.process_params(params)
            res['l0'] = np.zeros((z.shape[0], l0.shape[0]))
        return res