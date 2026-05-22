import numpy as np
import scipy as sp

class BDF2State():
    def __init__(self):
        self.x = None        # x_n
        self.v = None        # v_n
        self.x_prev = None   # x_{n-1}
        self.v_prev = None   # v_{n-1}
        self.t = None

class BDF2:
    def __init__(self, h, M):
        self.h = h
        self.M = M

    # BDF2-consistent velocity:
    # v_{n+1} = (3 x_{n+1} - 4 x_n + x_{n-1}) / (2h)
    def compute_v(self, x_new, state):
        h = self.h
        return (3.0 * x_new - 4.0 * state.x + state.x_prev) / (2.0 * h)

    def residual(self, x_new, state, model):
        h = self.h
        M = self.M

        x_n    = state.x
        x_nm1  = state.x_prev
        v_n    = state.v
        v_nm1  = state.v_prev

        # v_{n+1} from BDF2 for x'
        v_new = self.compute_v(x_new, state)

        # BDF2 on v' (acceleration):
        # a_{n+1} ≈ (3 v_{n+1} - 4 v_n + v_{n-1}) / (2h)
        # Your original residual used: M h (v_{n+1} - v_n) + h^2 * force = 0
        # so here we replace (v_{n+1} - v_n) with the BDF2 derivative:
        inertial = M @ (0.5 * h * (3.0 * v_new - 4.0 * v_n + v_nm1))

        # same force definition as your BDF1 code:
        dv_dx = 3.0 / (2.0 * h)
        force_x = model.gradient_x(x_new, v_new)
        force_v = model.gradient_v(x_new, v_new)
        force   = force_x + dv_dx * force_v

        return inertial + (h * h) * force

    def jacobian(self, x_new, state, model):
        h = self.h
        M = self.M

        v_new = self.compute_v(x_new, state)

        H_xx = model.hess_xx(x_new, v_new)
        H_xv = model.hess_xv(x_new, v_new)
        H_vx = model.hess_vx(x_new, v_new)
        H_vv = model.hess_vv(x_new, v_new)

        # v_new = (3 x_new - 4 x_n + x_{n-1}) / (2h)
        dv_dx = 3.0 / (2.0 * h)

        # inertial = M * (0.5 * h * (3 v_new + const))
        # d(inertial)/dx = M * 0.5 * h * 3 * dv_dx = (9/4) * M
        J_inertial = (9.0 / 4.0) * M

        # For the force we keep the same pattern as your Euler code,
        # but scaled by dv_dx instead of 1/h if you want to be precise:
        #
        # force = grad_x + (1/h) grad_v(x, v(x))
        # d(force)/dx ≈ H_xx + (1/h) * H_vx * dv_dx
        #
        K_eff = H_xx + (dv_dx) * H_vx + H_xv * (dv_dx) + (dv_dx)*(dv_dx) * H_vv


        return J_inertial +  (h * h) * K_eff

    def update_state(self, x_new, state):
        h = self.h

        # BDF2-consistent v_{n+1}
        v_new = self.compute_v(x_new, state)

        # shift history
        state.x_prev = state.x.copy()
        state.v_prev = state.v.copy()

        state.x = x_new.copy()
        state.v = v_new.copy()
        state.t += h
        return state
    
    def rest_state(self, x0, v0=None):
        s = BDF2State()
        s.x = x0.copy()
        if v0 is not None:
            s.v = v0.copy()
        else:
            s.v = np.zeros_like(x0)
        s.t = 0
        s.x_prev = s.x.copy()
        s.v_prev = s.v.copy()
        return s
    