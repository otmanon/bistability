import numpy as np
import scipy as sp


class MidpointState:
    """State container for implicit midpoint method."""
    def __init__(self):
        self.x = None
        self.v = None
        self.t = 0.0
        # Dummy attributes for interface compatibility with BDF2
        self.x_prev = None
        self.v_prev = None


class DiffImplicitMidpoint:
    """
    Implicit Midpoint integrator (symplectic, conserves angular momentum).

    Implicit midpoint for M a = f(x, v):
        M (v_{n+1} - v_n) = h * f(x_{mid}, v_{mid})
    where:
        x_{mid} = (x_{n+1} + x_n) / 2
        v_{mid} = (x_{n+1} - x_n) / h
        v_{n+1} = 2 * (x_{n+1} - x_n) / h - v_n

    Residual in x_{n+1} (substituting v_{n+1}):
        R = (2/h) * M * (x_{n+1} - x_n - h*v_n) + h * grad_E(x_mid, v_mid) = 0

    where grad_E = dE/dx is the energy gradient (model.gradient_x returns this),
    so force f = -grad_E.
    """

    def __init__(self, h, M):
        self.h = h
        self.M = M

    def compute_v_mid(self, x_new, state):
        """v_{mid} = (x_{n+1} - x_n) / h"""
        return (x_new - state.x) / self.h

    def compute_x_mid(self, x_new, state):
        """x_{mid} = (x_{n+1} + x_n) / 2"""
        return 0.5 * (x_new + state.x)

    def compute_v_new(self, x_new, x, x_prev=None):
        """
        Interface-compatible version: v_{n+1} = 2*(x_{n+1} - x_n)/h - v_n.
        
        NOTE: For midpoint, we need v_n, not x_prev. This method provides
        a simple approximation v_new = (x_new - x)/h for cases where
        only positions are available. Prefer compute_v_new_from_state.
        """
        return (x_new - x) / self.h

    def compute_v_new_from_state(self, x_new, state):
        """v_{n+1} = 2*(x_{n+1} - x_n)/h - v_n"""
        h = self.h
        return 2.0 * (x_new - state.x) / h - state.v

    def residual(self, x_new, state, model, params):
        """
        R = (2/h)*M*(x_{n+1} - x_n - h*v_n) + h*[0.5*dE/dx(x_mid,v_mid) + (1/h)*dE/dv(x_mid,v_mid)]

        Chain rule for dE(x_mid, v_mid)/dx_{n+1}:
            dx_mid/dx_{n+1} = 1/2
            dv_mid/dx_{n+1} = 1/h
        So:
            dE/dx_{n+1} = (1/2)*dE/dx_mid + (1/h)*dE/dv_mid
        """
        h = self.h
        M = self.M

        x_mid = self.compute_x_mid(x_new, state)
        v_mid = self.compute_v_mid(x_new, state)

        # Inertial: (2/h)*M*(x_{n+1} - x_n - h*v_n)
        inertial = (2.0 / h) * M @ (x_new - state.x - h * state.v)

        # Energy gradient at midpoint, chain-ruled to x_{n+1}
        dx_mid_dx = 0.5
        dv_mid_dx = 1.0 / h

        grad_x = model.gradient_x(x_mid, v_mid, params)
        grad_v = model.gradient_v(x_mid, v_mid, params)

        force = dx_mid_dx * grad_x + dv_mid_dx * grad_v

        return inertial + h * force

    def jacobian(self, x_new, state, model, params):
        """
        J = dR/dx_{n+1}
          = (2/h)*M + h * d/dx_{n+1}[0.5*dE/dx + (1/h)*dE/dv]

        Inner chain rule (all Hessians evaluated at x_mid, v_mid):
          d/dx_{n+1}[0.5*dE/dx] = 0.5*(0.5*H_xx + (1/h)*H_vx)
          d/dx_{n+1}[(1/h)*dE/dv] = (1/h)*(0.5*H_xv + (1/h)*H_vv)

        J = (2/h)*M + h*[0.25*H_xx + 0.5/h*(H_xv + H_vx) + (1/h^2)*H_vv]
        """
        h = self.h
        M = self.M

        x_mid = self.compute_x_mid(x_new, state)
        v_mid = self.compute_v_mid(x_new, state)

        H_xx = model.hess_xx(x_mid, v_mid, params)
        H_xv = model.hess_xv(x_mid, v_mid, params)
        H_vx = model.hess_vx(x_mid, v_mid, params)
        H_vv = model.hess_vv(x_mid, v_mid, params)

        dx_mid_dx = 0.5
        dv_mid_dx = 1.0 / h

        K_eff = (dx_mid_dx * dx_mid_dx * H_xx
                 + dx_mid_dx * dv_mid_dx * H_vx
                 + dv_mid_dx * dx_mid_dx * H_xv
                 + dv_mid_dx * dv_mid_dx * H_vv)

        J = (2.0 / h) * M + h * K_eff
        J = J.tocsc()

        return J

    def update_state(self, x_new, state):
        """Update state after a successful solve."""
        v_new = self.compute_v_new_from_state(x_new, state)

        state.x_prev = state.x.copy()  # for interface compat
        state.v_prev = state.v.copy()

        state.x = x_new.copy()
        state.v = v_new.copy()
        state.t += self.h
        return state

    def rest_state(self, x0, v0=None):
        """Create initial state."""
        s = MidpointState()
        s.x = x0.copy()
        s.v = v0.copy() if v0 is not None else np.zeros_like(x0)
        s.t = 0
        # Dummy for interface compat
        s.x_prev = x0.copy()
        s.v_prev = s.v.copy()
        return s

    def partial_derivatives_wrt_state(self, x_new, state, model, params):
        """
        dR/dx_n and dR/dv_n for adjoint backpropagation.

        R = (2/h)*M*(x_{n+1} - x_n - h*v_n) + h*[0.5*dE/dx(x_mid,v_mid) + (1/h)*dE/dv(x_mid,v_mid)]

        Derivatives of midpoint quantities w.r.t. x_n:
            dx_mid/dx_n = 1/2,   dv_mid/dx_n = -1/h

        dR/dx_n = -(2/h)*M + h*[
            0.5*(0.5*H_xx + (-1/h)*H_vx) + (1/h)*(0.5*H_xv + (-1/h)*H_vv)
        ]
        = -(2/h)*M + h*[0.25*H_xx - 0.5/h*H_vx + 0.5/h*H_xv - 1/h^2*H_vv]

        dR/dv_n = -2*M    (only from inertial term; x_mid, v_mid don't depend on v_n)
        """
        h = self.h
        M = self.M

        x_mid = self.compute_x_mid(x_new, state)
        v_mid = self.compute_v_mid(x_new, state)

        H_xx = model.hess_xx(x_mid, v_mid, params)
        H_xv = model.hess_xv(x_mid, v_mid, params)
        H_vx = model.hess_vx(x_mid, v_mid, params)
        H_vv = model.hess_vv(x_mid, v_mid, params)

        # Outer chain rule coefficients (from the force term)
        dx_mid_dx_new = 0.5
        dv_mid_dx_new = 1.0 / h

        # Inner chain rule w.r.t. x_n
        dx_mid_dx_n = 0.5
        dv_mid_dx_n = -1.0 / h

        K_eff_xn = (dx_mid_dx_new * dx_mid_dx_n * H_xx
                    + dx_mid_dx_new * dv_mid_dx_n * H_vx
                    + dv_mid_dx_new * dx_mid_dx_n * H_xv
                    + dv_mid_dx_new * dv_mid_dx_n * H_vv)

        dR_dx_n = -(2.0 / h) * M + h * K_eff_xn

        # Check for cached x_prev dependency
        dR_cache_x = model.hess_x_xprev(x_mid, v_mid, params)
        if not isinstance(dR_cache_x, int):
            dR_dx_n = dR_dx_n + h * dx_mid_dx_new * dR_cache_x

        # dR/dv_n = -2*M
        dR_dv_n = -2.0 * M

        # Midpoint has no x_prev or v_prev dependency
        n = x_new.shape[0]
        dR_dx_prev = sp.sparse.csc_matrix((n, n))
        dR_dv_prev = sp.sparse.csc_matrix((n, n))

        return dR_dx_n, dR_dx_prev, dR_dv_n, dR_dv_prev

    def partial_derivatives_wrt_params(self, x_new, state, model, params):
        """
        dR/dtheta = h * [0.5 * d2E/(dx dtheta) + (1/h) * d2E/(dv dtheta)]
        evaluated at (x_mid, v_mid).
        """
        h = self.h

        x_mid = self.compute_x_mid(x_new, state)
        v_mid = self.compute_v_mid(x_new, state)

        dR_dparams = {}

        d2E_dx_dparams = model.hess_xparams(x_mid, v_mid, params)
        d2E_dv_dparams = model.hess_vparams(x_mid, v_mid, params)

        dx_mid_dx = 0.5
        dv_mid_dx = 1.0 / h

        for key in d2E_dx_dparams.keys():
            assert key in d2E_dv_dparams, f"Parameter {key} missing from hess_vparams"
            df_dparams = dx_mid_dx * d2E_dx_dparams[key] + dv_mid_dx * d2E_dv_dparams[key]
            dR_dparams[key] = h * df_dparams

        return dR_dparams


def grad_midpoint_step(model, integrator, state, params, x_new, dL_dx_new):
    """
    Adjoint method for implicit midpoint.
    """
    H = integrator.jacobian(x_new, state, model, params)

    dR_dx_n, dR_dx_prev, dR_dv_n, dR_dv_prev = \
        integrator.partial_derivatives_wrt_state(x_new, state, model, params)

    dR_dparams = integrator.partial_derivatives_wrt_params(x_new, state, model, params)

    lambda_vec = sp.sparse.linalg.spsolve(H.T.tocsc(), dL_dx_new)

    dL_dx_n = -dR_dx_n.T @ lambda_vec
    dL_dv_n = -dR_dv_n.T @ lambda_vec
    dL_dx_prev = -dR_dx_prev.T @ lambda_vec
    dL_dv_prev = -dR_dv_prev.T @ lambda_vec

    dL_dstate = {
        "dL_dx": dL_dx_n,
        "dL_dv": dL_dv_n,
        "dL_dx_prev": dL_dx_prev,
        "dL_dv_prev": dL_dv_prev,
    }

    dL_dparams = {}
    for key, dR_dtheta in dR_dparams.items():
        dL_dparams[key] = -dR_dtheta.T @ lambda_vec

    return dL_dstate, dL_dparams