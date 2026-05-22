import numpy as np
import scipy as sp


class StaticState:
    """Minimal state for static equilibrium — just position."""
    def __init__(self):
        self.x = np.array([])


class DiffStatic:
    def __init__(self):
        pass

    def residual(self, x_new, state, model, params):
        force = model.gradient_x(x_new, x_new*0, params)
        return force

    def jacobian(self, x_new, state, model, params):
        K = model.hess_xx(x_new, x_new*0, params)
        K = K.tocsc()
        return K

    def update_state(self, x_new, state):
        state.x = x_new.copy()
        return state

    def rest_state(self, x0):
        s = StaticState()
        s.x = x0.copy()
        return s

    def partial_derivatives_wrt_state(self, x_new, state, model, params):
        # dR/dx_n only exists if model caches previous x (e.g. contact)
        dR_dx_n = model.hess_x_xprev(x_new, x_new*0, params)
        return dR_dx_n

    def partial_derivatives_wrt_params(self, x_new, state, model, params):
        d2E_dx_dparams = model.hess_xparams(x_new, x_new*0, params)

        dR_dparams = {}
        for key in d2E_dx_dparams.keys():
            dR_dparams[key] = d2E_dx_dparams[key]

        return dR_dparams


def grad_static_step(model, integrator, state, params, x_new, dL_dx_new):
    # 1) Jacobian wrt x_new
    H = integrator.jacobian(x_new, state, model, params)

    # 2) Partial derivatives wrt previous state
    dR_dx_n = integrator.partial_derivatives_wrt_state(x_new, state, model, params)

    # 3) Partial derivatives wrt params
    dR_dparams = integrator.partial_derivatives_wrt_params(x_new, state, model, params)

    # 4) Solve adjoint system: H^T lambda = dL/dx_new
    lambda_vec = sp.sparse.linalg.spsolve(H.tocsc(), dL_dx_new)

    # 5) State gradients
    dL_dstate = {}
    if not isinstance(dR_dx_n, int):
        dL_dx_n = -dR_dx_n.T @ lambda_vec
        dL_dstate["dL_dx"] = dL_dx_n

    # 6) Param gradients
    dL_dparams = {}
    for key, dR_dtheta in dR_dparams.items():
        if not params.__dict__[key].requires_grad:
            continue
        dL_dparams[key] = -dR_dtheta.T @ lambda_vec

    return dL_dstate, dL_dparams


# ─────────────────────────────────────────────────────────────────────────────
# Reduced-space version: x = U @ z + x_bar
# ─────────────────────────────────────────────────────────────────────────────


class ReducedDiffStatic:
    """
    Static equilibrium in reduced coordinates z where x = U @ z + x_bar.

    Expects a ReducedModel whose methods accept (z, params) and return
    reduced-space quantities (k x k hessians, k x 1 gradients, etc.).
    """

    def __init__(self, U, x_bar):
        self.U = U
        self.UT = U.T
        self.x_bar = x_bar
        self.k = U.shape[1]

    def residual(self, z_new, state, model, params):
        force = model.gradient_x(z_new, params)
        return force

    def jacobian(self, z_new, state, model, params):
        K = model.hess_xx(z_new, params)
        return K

    def update_state(self, z_new, state):
        state.x = z_new.copy()
        return state

    def rest_state(self, z0):
        s = StaticState()
        s.x = z0.copy()
        return s

    def partial_derivatives_wrt_state(self, z_new, state, model, params):
        dR_dz_n = model.hess_x_xprev(z_new, params)
        return dR_dz_n

    def partial_derivatives_wrt_params(self, z_new, state, model, params):
        d2E_dz_dparams = model.hess_xparams(z_new, params)

        dR_dparams = {}
        for key in d2E_dz_dparams.keys():
            dR_dparams[key] = d2E_dz_dparams[key]

        return dR_dparams


def grad_reduced_static_step(model, integrator, state, params, z_new, dL_dz_new):
    """
    Adjoint backward step for reduced static equilibrium.

    model:      ReducedModel (accepts z in reduced coords)
    integrator: ReducedDiffStatic
    state:      StaticState in reduced coords
    params:     Parameters
    z_new:      (k, 1) solved reduced position
    dL_dz_new:  (k, 1) incoming adjoint from loss
    """
    # 1) Reduced Jacobian (dense k x k)
    H = integrator.jacobian(z_new, state, model, params)

    # 2) Partial derivatives wrt previous state
    dR_dz_n = integrator.partial_derivatives_wrt_state(z_new, state, model, params)

    # 3) Partial derivatives wrt params
    dR_dparams = integrator.partial_derivatives_wrt_params(z_new, state, model, params)

    # 4) Dense adjoint solve: H^T lambda = dL/dz_new
    dL_flat = dL_dz_new.ravel()
    lambda_vec = np.linalg.solve(H.T, dL_flat)
    lambda_vec = lambda_vec.reshape(-1, 1)

    # 5) State gradients
    dL_dstate = {}
    if not isinstance(dR_dz_n, int):
        dL_dz_n = -dR_dz_n.T @ lambda_vec
        dL_dstate["dL_dx"] = dL_dz_n

    # 6) Param gradients
    dL_dparams = {}
    for key, dR_dtheta in dR_dparams.items():
        if not params.__dict__[key].requires_grad:
            continue
        dL_dparams[key] = -dR_dtheta.T @ lambda_vec

    return dL_dstate, dL_dparams
