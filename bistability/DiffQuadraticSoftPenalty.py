import simkit as sk

from .DiffQuadraticTerm import DiffQuadraticTerm
class DiffQuadraticSoftPenaltyTerm(DiffQuadraticTerm):
    def __init__(self, bI, bc, nv, gamma, pinned_dims=None):
        self.bI = bI
        self.bc = bc
        self.pinned_dims = pinned_dims
        Q, b, SGamma = sk.dirichlet_penalty(bI, bc, nv, gamma, return_SGamma=True)
        self.SGamma = SGamma
        super().__init__(Q, b)