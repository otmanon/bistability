import numpy as np
class ImplicitMidpointState():
    def __init__(self):
        self.x = None
        self.v = None
        self.t = None

class ImplicitMidpoint():
    def __init__(self, h, M):
        self.h = h
        self.M = M
        
    def compute_v(self, x_new, state):
        # New velocity consistent with implicit midpoint
        return 2 * (x_new - state.x) / self.h - state.v
    
    def residual(self, x_new, state, model):
        h = self.h
        M = self.M
        
        x_old = state.x
        v_old = state.v
        
        y = x_old + h * v_old
        inertial = M @ (x_new - y)
        
        v_mid = (x_new - x_old) / h
        x_mid = (x_new + x_old) / 2
        force_x = model.gradient_x(x_mid, v_mid)
        force_v = model.gradient_v(x_mid, v_mid)

        dv_dx = 1.0/h
        force = force_x + dv_dx * force_v
        
        return inertial + 0.5 *(h*h) * force
    
    def jacobian(self, x_new, state, model):
        h = self.h
        M = self.M
        
        x_old = state.x
        v_old = state.v
        
        v_mid = (x_new - x_old) / h
        x_mid = (x_new + x_old) / 2
        
        H_xx = model.hess_xx(x_mid, v_mid)
        H_xv = model.hess_xv(x_mid, v_mid)
        H_vx = model.hess_vx(x_mid, v_mid)
        H_vv = model.hess_vv(x_mid, v_mid)

        dv_dx = 1.0/h
        K_eff = H_xx + (dv_dx) * H_vx + H_xv * (dv_dx) + (dv_dx)*(dv_dx) * H_vv


        J = M + 0.25 * (h*h) * K_eff
        # def energy(x):
        #     res = self.residual(x, state, model)
        #     return res
            
        # import simkit as sk
        # J_fd = sk.gradient_cfd(energy, x_new.reshape(-1, 1), h=1e-5)[:, 0, :]
        
        
        # J_np = J.todense()
        
        # err_J = J_np - J_fd
        # print(err_J)
        # print(f"Error in Jacobian: {np.linalg.norm(err_J)}")
            
        
        return J
    
    
    def update_state(self, x_new, state):
        h = self.h
        v_new = self.compute_v(x_new, state)
        state.v = v_new.copy()
        state.x = x_new.copy()
        state.t += h    
        return state
    
    def rest_state(self, x0, v0=None):
        s = ImplicitMidpointState()
        s.x = x0.copy()
        if v0 is not None:
            s.v = v0.copy()
        else:
            s.v = np.zeros_like(x0)
        s.t = 0
        return s
    