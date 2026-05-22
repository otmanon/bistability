import numpy as np

class ImplicitEulerState():
    def __init__(self):
        self.x = None
        self.v = None
        self.t = None
    
class ImplicitEuler:
    def __init__(self, h, M):
        self.h = h
        self.M = M

    def compute_v(self, x_new, state):
        # New velocity consistent with implicit Euler definition
        return (x_new - state.x) / self.h

    def residual(self, x_new, state, model):
        h = self.h
        M = self.M

        x_old = state.x
        v_old = state.v

        # velocity at new configuration
        v_new = self.compute_v(x_new, state)

        # y 
        y = x_old + h * v_old
        # inertial term
        inertial = M @ (x_new - y)

        # total force = ∂E/∂x + (∂E/∂v)*(dv/dx)
        # but dv/dx = (1/h) * I, so:
        # force = grad_x + (1/h) * grad_v
        dv_dx = 1.0 / h
        force_x = model.gradient_x(x_new, v_new)
        force_v = model.gradient_v(x_new, v_new)

        force = force_x + dv_dx * force_v

        res = inertial  + (h*h) * force
        return res

    def jacobian(self, x_new, state, model):
        h = self.h
        M = self.M

        # compute v_new consistently
        v_new = self.compute_v(x_new, state)

        # Hessian pieces
        H_xx = model.hess_xx(x_new, v_new)      # d/dx grad_x
        H_xv = model.hess_xv(x_new, v_new)      # d/dv grad_x
        H_vx = model.hess_vx(x_new, v_new)      # (symmetry: d/dx grad_v)
        H_vv = model.hess_vv(x_new, v_new)      # d/dv grad_v

        

        dv_dx = 1.0 / h
        K_eff = H_xx + (dv_dx) * H_vx + H_xv * (dv_dx) + (dv_dx)*(dv_dx) * H_vv

        J = M + (h * h) * K_eff
        
        # def energy(x):
        #     res = self.residual(x, state, model)
        #     return res
        
        # import simkit as sk
        # J_fd = sk.gradient_cfd(energy, x_new.reshape(-1, 1), h=1e-6)[:, 0, :]
        
        
        # J_np = J.todense()
        
        # err_J = J_np - J_fd
        # print(err_J)
        # print(f"Error in Jacobian: {np.linalg.norm(err_J)}")

        return J

    def update_state(self, x_new, state):
        h = self.h
        v_new = (x_new - state.x) / h

        state.x = x_new.copy()
        state.v = v_new.copy()
        state.t += h
        return state
    
    def rest_state(self, x0, v0=None):
        s = ImplicitEulerState()
        s.x = x0.copy()
        
        if v0 is not None:
            s.v = v0.copy()
        else:   
            s.v = np.zeros_like(x0)
        s.t = 0
        return s
    