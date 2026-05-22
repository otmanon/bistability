import numpy as np
import scipy as sp

import simkit as sk
from .DiffEnergies import DiffEnergyTerm

class DiffBendingTerm(DiffEnergyTerm):
    def __init__(self, X, E, ym=None, theta0=None, w=None, th=None):
                
        if ym is None:
            ym = np.ones((E.shape[0], 1)) * 1.0
        if theta0 is None:
            theta0 = sk.hinge_angles(X, E).reshape(-1, 1)
        if w is None:
            w = np.ones((E.shape[0], 1)) * 1.0
        if th is None:
            th = np.ones((E.shape[0], 1)) * 1.0
            
        # Assert ym, theta0 are all E.shape[0] x 1 vectors
        assert ym.shape == (E.shape[0], 1), f"ym should be shape {(E.shape[0], 1)}, got {ym.shape}"
        assert theta0.shape == (E.shape[0], 1), f"theta0 should be shape {(E.shape[0], 1)}, got {theta0.shape}"
        assert w.shape == (E.shape[0], 1), f"w should be shape {(E.shape[0], 1)}, got {w.shape}"
        assert th.shape == (E.shape[0], 1), f"th should be shape {(E.shape[0], 1)}, got {th.shape}"
        
        self.X = X
        self.E = E
        self.ym = ym
        self.theta0 = theta0
        self.w = w
        self.th = th
        self.I2 = w *(th ** 3) / 12 
        self.ymI = ym * self.I2
        self.l_joints = sk.joint_lengths(X, E)
        
    def value(self, x, v, params):
        e = sk.energies.bending_energy_x(x, self.E, self.theta0, self.ymI, self.l_joints)
        return np.sum(e)
    
    def grad_x(self, x, v, params):
        g = sk.energies.bending_gradient_x(x, self.E, self.theta0, self.ymI, self.l_joints)
        return g
    
    def hess_xx(self, x, v, params):
        H = sk.energies.bending_hessian_x(x, self.E, self.theta0, self.ymI, self.l_joints)
        return H
    
    
    

    
# class DampedBendingTermFD(EnergyTerm):
#     def __init__(self, X, E, dt : float, beta: np.ndarray = None, w: np.ndarray = None, th: np.ndarray = None):
        
#         if beta is None:
#             beta = np.ones((E.shape[0], 1)) * 1.0
#         if w is None:
#             w = np.ones((E.shape[0], 1)) * 1.0
#         if th is None:
#             th = np.ones((E.shape[0], 1)) * 1.0

#         assert w.shape == (E.shape[0], 1), f"w should be shape {(E.shape[0], 1)}, got {w.shape}"
#         assert th.shape == (E.shape[0], 1), f"th should be shape {(E.shape[0], 1)}, got {th.shape}"
        
#         self.X = X
#         self.E = E
#         self.beta = beta
#         self.w = w
#         self.dt = dt
#         self.th = th
#         self.I2 = w *(th ** 3) / 12 
#         self.betaI = beta * self.I2
#         self.l_joints = sk.joint_lengths(X, E)
        
    
#     def per_timestep_precomp(self, x, v, t):
#         self.v0 = v.copy()
#         self.x0 = x.copy()
#         self.theta0_prev = sk.hinge_angles(self.x0.reshape(-1, 2), self.E)
#         return
    
#     def value(self, x, v):
#         e = sk.energies.bending_energy(x, self.E, self.theta0_prev, self.betaI, self.l_joints)
#         return np.sum(e) / self.dt**2
        
#     def grad_x(self, x, v):
#         g = sk.energies.bending_gradient(x, self.E, self.theta0_prev, self.betaI, self.l_joints)
#         return g / self.dt**2
        
#     def hess_xx(self, x, v):
#         H = sk.energies.bending_hessian(x, self.E, self.theta0_prev, self.betaI, self.l_joints)
#         return H / self.dt**2