
import numpy as np
import scipy as sp
from .ModelParameters import Parameters, Param
from enum import Enum
from typing import List

import simkit as sk


from .DiffEnergies import DiffEnergyTerm
from .DiffLinearTerm import DiffLinearTerm


class DiffImpulseTerm(DiffLinearTerm):
    def __init__(self, X, F, I_impulse, BC_impulse, D, A):
        self.F = F
        self.dim = X.shape[1]
        
        self.I = I_impulse
        self.BC = BC_impulse
        self.D = D
        
        self.dir = np.array([np.cos(D.flatten()), np.sin(D.flatten())]).T
        self.volume = sk.volume(X, F).reshape(-1, 1)
        self.vI = self.volume[self.I]
        self.force = self.dir / self.vI
        
        self.a = A
        
        
        self.BCI = self.BC
        self.F_local = self.F[self.I]
        
        B = np.zeros((X.shape[0], self.dim))
        B[self.F_local[:, 0], :] -= self.force * self.a * self.BC[:, [0]]
        B[self.F_local[:, 1], :] -= self.force * self.a * self.BC[:, [1]]
        B[self.F_local[:, 2], :] -= self.force * self.a * self.BC[:, [2]]
        self.b = B.reshape(-1, 1)
        
        
        
    def per_timestep_precomp(self, x, v, params : Parameters):
        # in 2D "D" is a scalar representing orientation relative to world frame (1, 0)       
        self.D = params["D"].reshape(-1, 1)

        self.dir = np.array([np.cos(self.D.flatten()), np.sin(self.D.flatten())]).T
        self.I = params["I"]
        self.BC = params["BC"]
        self.vI = self.volume[self.I]
        self.BCI = self.BC[self.I]
        self.F_local = self.F[self.I]
        self.force = self.dir / self.vI
        
        self.a = params["a"].reshape(-1, 1)
        B = np.zeros((x.shape[0]//self.dim, self.dim))
        B -= self.force * self.a * self.BCI[self.F_local[:, 0], :]
        B -= self.force * self.a * self.BCI[self.F_local[:, 1], :]
        B -= self.force * self.a * self.BCI[self.F_local[:, 2], :]
        
        self.b = B.reshape(-1, 1)
            
