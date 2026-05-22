import numpy as np
import scipy as sp

        
from .BDF2 import BDF2State
class DiffBDF2:
    def __init__(self, h, M):
        self.h = h
        self.M = M

    # BDF2-consistent velocity:
    # v_{n+1} = (3 x_{n+1} - 4 x_n + x_{n-1}) / (2h)
    def compute_v(self, x_new, state):
        h = self.h
        return (3.0 * x_new - 4.0 * state.x + state.x_prev) / (2.0 * h)
    
    def compute_v_new(self, x_new, x, x_prev):
        h = self.h
        return (3.0 * x_new - 4.0 * x + x_prev) / (2.0 * h)

    def residual(self, x_new, state, model, params):
        h = self.h
        M = self.M

        x_n    = state.x
        x_nm1  = state.x_prev
        v_n    = state.v
        v_nm1  = state.v_prev

        # v_{n+1} from BDF2 for x'
        v_new = self.compute_v(x_new, state)

        inertial = M @ (0.5 * h * (3.0 * v_new - 4.0 * v_n + v_nm1))

        dv_dx = 3.0 / (2.0 * h)
        force_x = model.gradient_x(x_new, v_new, params)
        force_v = model.gradient_v(x_new, v_new, params)
        force   = force_x + dv_dx * force_v

        return inertial + (h * h) * force

    def jacobian(self, x_new, state, model, params):
        h = self.h
        M = self.M

        v_new = self.compute_v(x_new, state)

        H_xx = model.hess_xx(x_new, v_new, params)
        H_xv = model.hess_xv(x_new, v_new, params)
        H_vx = model.hess_vx(x_new, v_new, params)
        H_vv = model.hess_vv(x_new, v_new, params)

        # v_new = (3 x_new - 4 x_n + x_{n-1}) / (2h)
        dv_dx = 3.0 / (2.0 * h)

        # inertial = M * (0.5 * h * (3 v_new + const))
        # d(inertial)/dx = M * 0.5 * h * 3 * dv_dx = (9/4) * M
        J_inertial = (9.0 / 4.0) * M

        K_eff = H_xx + (dv_dx) * H_vx + H_xv * (dv_dx) + (dv_dx)*(dv_dx) * H_vv

        J = J_inertial +  (h * h) * K_eff
        J = J.tocsc()
    
        return J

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
    
    

    def partial_derivatives_wrt_state(self, x_new, state, model, params):
        h = self.h
        M = self.M
   
        v_new = self.compute_v(x_new, state)
        
        dv_dx = 3.0 / (2.0 * h)
        # 1. dR/dx_n
        dv_np1_dx_n = -2.0 / h
        dinertial_dx_n =  - 3.0 * M
        dforce_dv_np1 = model.hess_xv(x_new, v_new, params) + dv_dx * model.hess_vv(x_new, v_new, params) 
        
        dR_dx_n = dinertial_dx_n + h**2 * ( dforce_dv_np1 * dv_np1_dx_n )
        
        dR_cache_x = model.hess_x_xprev(x_new, v_new, params)
        if not isinstance(dR_cache_x, int):
            dR_dx_n = dR_dx_n + h**2 * dR_cache_x
            
        # 2. dR/dx_{n-1}
        # dR_dx_prev =   3.0/4.0 * M 
        dv_np1_dx_prev = 1.0 / (2.0 * h)
        
        dR_dx_prev = 3.0/4.0 * M + (h * h) * dforce_dv_np1 * dv_np1_dx_prev
        # 3. dR/dv_n
        dR_dv_n = - 2.0 * h * M  

        # 4. dR/dv_{n-1}
        dR_dv_prev = 0.5 * h * M 

        return dR_dx_n, dR_dx_prev, dR_dv_n, dR_dv_prev
    
    def partial_derivatives_wrt_params(self, x_new, state, model, params):
        h = self.h
        v_new = self.compute_v(x_new, state)

        dR_dparams = {}
        
        d2E_dx_dparams = model.hess_xparams(x_new, v_new, params)
        d2E_dv_dparams = model.hess_vparams(x_new, v_new, params)

        dv_dx = 3.0 / (2.0 * h)
        
        # Iterate through the keys returned by hess_xparams (these are the differentiable ones)
        for key in d2E_dx_dparams.keys():
            # The key comes from hess_xparams, which already filtered for differentiable params
            # So we don't need to check requires_grad here
            
            assert key in d2E_dv_dparams, f"Parameter {key} missing from hess_vparams"
            
            df_dparams = d2E_dx_dparams[key] + dv_dx * d2E_dv_dparams[key]
            
            dR_dparams[key] = h * h * df_dparams
        
        return dR_dparams
def grad_bdf2_step(model, integrator, state, params,
                              x_new, dL_dx_new):
    # 1) Rebuild Jacobian wrt x_new (you already have this)
    H = integrator.jacobian(x_new, state, model, params)   # dR/dx_{n+1}

    # 2) Compute partial derivatives of residual wrt old state
    dR_dx_n, dR_dx_prev, dR_dv_n, dR_dv_prev = \
        integrator.partial_derivatives_wrt_state(x_new, state, model, params)

    # 3) Compute partial derivatives wrt params
    dR_dparams = integrator.partial_derivatives_wrt_params(x_new, state, model, params)

    # 4) Solve adjoint system: H^T λ = dL/dx_{n+1}
    lambda_vec = sp.sparse.linalg.spsolve(H.tocsc(), dL_dx_new)

    # 5) State gradients
    dL_dx_n     = - dR_dx_n.T     @ lambda_vec
    dL_dv_n     = - dR_dv_n.T     @ lambda_vec
    dL_dx_prev  = - dR_dx_prev.T  @ lambda_vec
    dL_dv_prev  = - dR_dv_prev.T  @ lambda_vec

    dL_dstate = \
    {
        "dL_dx": dL_dx_n,
        "dL_dv": dL_dv_n,
        "dL_dx_prev": dL_dx_prev,
        "dL_dv_prev": dL_dv_prev
    }
    # 6) Param gradients
    dL_dparams = {}

    for key, dR_dtheta in dR_dparams.items():   
        if not params.__dict__[key].requires_grad:
            continue
        # dR_dθ is (N, P_key)
        dL_dparams[key] = - dR_dtheta.T @ lambda_vec    # shape (P_key,)
        
    return dL_dstate, dL_dparams




import numpy as np
import scipy as sp

from .BDF2 import BDF2State


class ReducedDiffBDF2:
    """
    BDF2 integrator in reduced coordinates z where x = U @ z + x_bar.
    
    Expects a ReducedModel whose methods accept (z, zd, params) and return
    reduced-space quantities (k x k hessians, k x 1 gradients, etc.).
    """
    
    def __init__(self, h, M, U, x_bar):
        self.h = h
        self.U = U
        self.UT = U.T
        self.x_bar = x_bar
        
        self.M = M
        # Precompute reduced mass matrix (dense, k x k)
        self.M_red = np.array(U.T @ M @ U)
        self.k = U.shape[1]

    def compute_v(self, z_new, state):
        h = self.h
        return (3.0 * z_new - 4.0 * state.x + state.x_prev) / (2.0 * h)

    def compute_v_new(self, z_new, z, z_prev):
        h = self.h
        return (3.0 * z_new - 4.0 * z + z_prev) / (2.0 * h)

    def residual(self, z_new, state, model, params):
        h = self.h
        M = self.M_red

        zd_new = self.compute_v(z_new, state)

        inertial = M @ (0.5 * h * (3.0 * zd_new - 4.0 * state.v + state.v_prev))

        dv_dz = 3.0 / (2.0 * h)
        force_x = model.gradient_x(z_new, zd_new, params)
        force_v = model.gradient_v(z_new, zd_new, params)
        force = force_x + dv_dz * force_v

        return inertial + (h * h) * force

    def jacobian(self, z_new, state, model, params):
        h = self.h
        M = self.M_red

        zd_new = self.compute_v(z_new, state)

        H_xx = model.hess_xx(z_new, zd_new, params)
        H_xv = model.hess_xv(z_new, zd_new, params)
        H_vx = model.hess_vx(z_new, zd_new, params)
        H_vv = model.hess_vv(z_new, zd_new, params)

        dv_dz = 3.0 / (2.0 * h)

        J_inertial = (9.0 / 4.0) * M

        K_eff = H_xx + dv_dz * H_vx + dv_dz * H_xv + dv_dz * dv_dz * H_vv

        J = J_inertial + (h * h) * K_eff
        return J

    def update_state(self, z_new, state):
        h = self.h
        zd_new = self.compute_v(z_new, state)

        state.x_prev = state.x.copy()
        state.v_prev = state.v.copy()
        state.x = z_new.copy()
        state.v = zd_new.copy()
        state.t += h
        return state

    def rest_state(self, z0, zd0=None):
        s = BDF2State()
        s.x = z0.copy()
        s.v = zd0.copy() if zd0 is not None else np.zeros_like(z0)
        s.t = 0
        s.x_prev = s.x.copy()
        s.v_prev = s.v.copy()
        return s

    def partial_derivatives_wrt_state(self, z_new, state, model, params):
        h = self.h
        M = self.M_red

        zd_new = self.compute_v(z_new, state)
        dv_dz = 3.0 / (2.0 * h)

        # dforce/dv_{n+1} in reduced space (k x k)
        H_xv = model.hess_xv(z_new, zd_new, params)
        H_vv = model.hess_vv(z_new, zd_new, params)
        dforce_dv_np1 = H_xv + dv_dz * H_vv

        # 1. dR/dz_n
        dv_np1_dz_n = -2.0 / h
        dinertial_dz_n = -3.0 * M
        dR_dz_n = dinertial_dz_n + h**2 * dforce_dv_np1 * dv_np1_dz_n

        dR_cache_x = model.hess_x_xprev(z_new, zd_new, params)
        if not isinstance(dR_cache_x, int):
            dR_dz_n = dR_dz_n + h**2 * dR_cache_x

        # Also handle x_vprev coupling
        dR_cache_v = model.hess_x_vprev(z_new, zd_new, params)

        # 2. dR/dz_{n-1}
        dv_np1_dz_prev = 1.0 / (2.0 * h)
        dR_dz_prev = 3.0 / 4.0 * M + h**2 * dforce_dv_np1 * dv_np1_dz_prev

        # 3. dR/dzd_n
        dR_dzd_n = -2.0 * h * M
        if not isinstance(dR_cache_v, int):
            # v_prev at step n is v_n, so hess_x_vprev contributes here
            dR_dzd_n = dR_dzd_n + h**2 * dR_cache_v

        # 4. dR/dzd_{n-1}
        dR_dzd_prev = 0.5 * h * M

        return dR_dz_n, dR_dz_prev, dR_dzd_n, dR_dzd_prev

    def partial_derivatives_wrt_params(self, z_new, state, model, params):
        h = self.h
        zd_new = self.compute_v(z_new, state)
        dv_dz = 3.0 / (2.0 * h)

        # These come back already projected (k x P) from ReducedModel
        d2E_dz_dparams = model.hess_xparams(z_new, zd_new, params)
        d2E_dzd_dparams = model.hess_vparams(z_new, zd_new, params)

        dR_dparams = {}
        for key in d2E_dz_dparams.keys():
            assert key in d2E_dzd_dparams, f"Parameter {key} missing from hess_vparams"
            df_dp = d2E_dz_dparams[key] + dv_dz * d2E_dzd_dparams[key]
            dR_dparams[key] = h**2 * df_dp

        return dR_dparams


def grad_reduced_bdf2_step(model, integrator, state, params, z_new, dL_dz_new):
    """
    Adjoint backward step for reduced BDF2.
    
    model:      ReducedModel (accepts z, zd in reduced coords)
    integrator: ReducedDiffBDF2
    state:      BDF2State in reduced coords
    params:     Parameters (same as full-space, param grads stay full-dimensional)
    z_new:      (k, 1) solved reduced position
    dL_dz_new:  (k, 1) incoming adjoint from loss
    """
    # 1) Reduced Jacobian (dense k x k)
    H = integrator.jacobian(z_new, state, model, params)

    # 2) Partial derivatives wrt state (all k x k)
    dR_dz_n, dR_dz_prev, dR_dzd_n, dR_dzd_prev = \
        integrator.partial_derivatives_wrt_state(z_new, state, model, params)

    # 3) Partial derivatives wrt params (k x P each)
    dR_dparams = integrator.partial_derivatives_wrt_params(z_new, state, model, params)

    # 4) Dense adjoint solve: H^T λ = dL/dz_{n+1}
    dL_flat = dL_dz_new.ravel()
    lambda_vec = np.linalg.solve(H.T, dL_flat)
    lambda_vec = lambda_vec.reshape(-1, 1)

    # 5) State gradients (all in reduced space)
    dL_dz_n     = -dR_dz_n.T     @ lambda_vec
    dL_dzd_n    = -dR_dzd_n.T    @ lambda_vec
    dL_dz_prev  = -dR_dz_prev.T  @ lambda_vec
    dL_dzd_prev = -dR_dzd_prev.T @ lambda_vec

    dL_dstate = {
        "dL_dx":      dL_dz_n,
        "dL_dv":      dL_dzd_n,
        "dL_dx_prev": dL_dz_prev,
        "dL_dv_prev": dL_dzd_prev,
    }

    # 6) Param gradients (params are still full-dimensional)
    dL_dparams = {}
    for key, dR_dtheta in dR_dparams.items():
        if not params.__dict__[key].requires_grad:
            continue
        # dR_dtheta is (k, P), lambda is (k, 1)
        dL_dparams[key] = -dR_dtheta.T @ lambda_vec

    return dL_dstate, dL_dparams