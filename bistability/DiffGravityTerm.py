import simkit as sk

from .DiffLinearTerm import DiffLinearTerm


class DiffGravityTerm(DiffLinearTerm):
    def __init__(self, X, E, rho, ag=-9.8):
        b = -sk.gravity_force(X, E, rho, ag).reshape(-1, 1)
        super().__init__(b)
        