import numpy as np
import scipy as sp

from .Energies import EnergyTerm

import simkit as sk

class MassSpringTerm(EnergyTerm):
    def __init__(self, X, E, ym: np.ndarray = None, l0: np.ndarray = None, w: np.ndarray = None, th: np.ndarray = None):
        
        if ym is None:
            ym = np.ones((E.shape[0], 1)) * 1.0
        if l0 is None:
            l0 = sk.edge_lengths(X, E).reshape(-1, 1)
        if w is None:
            w = np.ones((E.shape[0], 1)) * 1.0
        if th is None:
            th = np.ones((E.shape[0], 1)) * 1.0

        # Assert ym, l0, w, th are all E.shape[0] x 1 vectors
        assert ym.shape == (E.shape[0], 1), f"ym should be shape {(E.shape[0], 1)}, got {ym.shape}"
        assert l0.shape == (E.shape[0], 1), f"l0 should be shape {(E.shape[0], 1)}, got {l0.shape}"
        assert w.shape == (E.shape[0], 1), f"w should be shape {(E.shape[0], 1)}, got {w.shape}"
        assert th.shape == (E.shape[0], 1), f"th should be shape {(E.shape[0], 1)}, got {th.shape}"

        self.X = X
        self.E = E
        self.ym = ym
        self.w = w
        self.th = th
        
        self.dim = X.shape[1]
        self.J = sk.edge_displacement_jacobian(X, E)
        self.Je = sp.sparse.kron(self.J, sp.sparse.identity(self.dim))
        self.vol0 = sk.edge_lengths(X, E).reshape(-1, 1) * w * th
        
        self.l0 = l0 
        
    def value(self, x, v):
        d = (self.Je @ x).reshape(-1, self.dim)
        e = sk.energies.mass_springs_energy_d(d, self.ym, self.vol0, self.l0)
        return np.sum(e)
        
    def grad_x(self, x, v):
        d = (self.Je @ x).reshape(-1, self.dim)
        dedd = sk.energies.mass_springs_gradient_dd(d, self.ym, self.vol0, self.l0)
        g = self.Je.T @ dedd.reshape(-1, 1)
        return g
        
    def hess_xx(self, x, v):
        d = (self.Je @ x).reshape(-1, self.dim)
        dedd = sk.energies.mass_springs_hessian_dd(d, self.ym, self.vol0, self.l0)
        # dedd = sk.psd_project(dedd)
        Q = sp.sparse.block_diag(dedd)
        H = self.Je.T @ Q @ self.Je
        return H
    
    
class DampedMassSpringTermFD(EnergyTerm):
    def __init__(self, X, E, dt : float, beta: np.ndarray = None, w: np.ndarray = None, th: np.ndarray = None):
        
        if beta is None:
            beta = np.ones((E.shape[0], 1)) * 1.0
            
        if w is None:
            w = np.ones((E.shape[0], 1)) * 1.0
        if th is None:
            th = np.ones((E.shape[0], 1)) * 1.0

        # Assert ym, l0, w, th are all E.shape[0] x 1 vectors
        assert beta.shape == (E.shape[0], 1), f"ym should be shape {(E.shape[0], 1)}, got {ym.shape}"
        assert w.shape == (E.shape[0], 1), f"w should be shape {(E.shape[0], 1)}, got {w.shape}"
        assert th.shape == (E.shape[0], 1), f"th should be shape {(E.shape[0], 1)}, got {th.shape}"

        self.X = X
        self.E = E
        self.beta = beta
        self.w = w
        self.th = th
        
        self.dt = dt
        
        self.dim = X.shape[1]
        self.J = sk.edge_displacement_jacobian(X, E)
        self.Je = sp.sparse.kron(self.J, sp.sparse.identity(self.dim))
        self.vol0 = sk.edge_lengths(X, E).reshape(-1, 1) * w * th
        
    
    def per_timestep_precomp(self, x, v, t):
        self.v0 = v.copy()
        self.x0 = x.copy()
        d_prev = (self.Je @ self.x0).reshape(-1, self.dim)
        self.l0_prev = np.linalg.norm(d_prev, axis=1)[:, None]
        return
    
    def value(self, x, v):
        d = (self.Je @ x).reshape(-1, self.dim)
        e = sk.energies.mass_springs_energy_d(d, self.beta, self.vol0, self.l0_prev)
        return np.sum(e) / self.dt**2
        
    def grad_x(self, x, v):
        d = (self.Je @ x).reshape(-1, self.dim)
        dedd = sk.energies.mass_springs_gradient_dd(d, self.beta, self.vol0, self.l0_prev)
        g = self.Je.T @ dedd.reshape(-1, 1)
        return g / self.dt**2
        
    def hess_xx(self, x, v):
        d = (self.Je @ x).reshape(-1, self.dim)
        dedd = sk.energies.mass_springs_hessian_dd(d, self.beta, self.vol0, self.l0_prev)
        # dedd = sk.psd_project(dedd)
        Q = sp.sparse.block_diag(dedd)
        H = self.Je.T @ Q @ self.Je
        return H / self.dt**2