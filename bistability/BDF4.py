import numpy as np

class BDF4State():
    def __init__(self):
        self.x = None        # x_n
        self.v = None        # v_n
        self.x_prev1 = None  # x_{n-1}
        self.v_prev1 = None
        self.x_prev2 = None  # x_{n-2}
        self.v_prev2 = None
        self.x_prev3 = None  # x_{n-3}
        self.v_prev3 = None
        self.t = None

class BDF4:
    def __init__(self, h, M):
        self.h = h
        self.M = M

    # velocity only needed for damping model
    def compute_v(self, x_new, s):
        h = self.h
        return (25*x_new
                - 48*s.x
                + 36*s.x_prev1
                - 16*s.x_prev2
                +  3*s.x_prev3) / (12*h)

    def residual(self, x_new, s, model):
        h = self.h
        M = self.M

        v_new = self.compute_v(x_new, s)
        # BDF4 combination
        inertia =M @ ((h/12.0) * (25.0 * v_new
               - 48.0 * s.v
               + 36.0 * s.v_prev1
               - 16.0 * s.v_prev2
               +  3.0 * s.v_prev3)) 

        dv_dx = 25.0/(12.0*h)
        
        force_x = model.gradient_x(x_new, v_new)
        force_v = model.gradient_v(x_new, v_new)

        force = force_x + dv_dx * force_v

        # Full BDF4 residual
        return inertia + (h*h) * force

    def jacobian(self, x_new, s, model):
        h = self.h
        M = self.M

        v_new = self.compute_v(x_new, s)

        H_xx = model.hess_xx(x_new, v_new)
        H_xv = model.hess_xv(x_new, v_new)
        H_vx = model.hess_vx(x_new, v_new)
        H_vv = model.hess_vv(x_new, v_new)

        dv_dx = 25.0/(12.0*h)

        # M * 25 * I   (derivative of bdf term w.r.t x_new)
        J_inertial =  M  * (625.0)/ (144.0)

        # H_xx = H_xx + (1/h) * H_vx * dv_dx
        K_eff = H_xx + (dv_dx) * H_vx + H_xv * (dv_dx) + (dv_dx)*(dv_dx) * H_vv


        J = J_inertial +  (h*h) * K_eff
        
        # def energy(x):
        #     res = self.residual(x, s, model)
        #     return res
        
        # import simkit as sk
        # J_fd = sk.gradient_cfd(energy, x_new.reshape(-1, 1), h=1e-5)[:, 0, :]
        
        
        # J_np = J.todense()
        
        # err_J = J_np - J_fd
        # print(err_J)
        # print(f"Error in Jacobian: {np.linalg.norm(err_J)}")
        
        
        return J

    def update_state(self, x_new, s):
        v_new = self.compute_v(x_new, s)

        s.x_prev3 = s.x_prev2.copy()
        s.x_prev2 = s.x_prev1.copy()
        s.x_prev1 = s.x.copy()

        s.v_prev3 = s.v_prev2.copy()
        s.v_prev2 = s.v_prev1.copy()
        s.v_prev1 = s.v.copy()
        
        s.x = x_new.copy()
        s.v = v_new.copy()
        s.t += self.h
        return s
    
    
    def rest_state(self, x0, v0=None):
        s = BDF4State()
        s.x = x0.copy()
        if v0 is not None:
            s.v = v0.copy()
        else:
            s.v = np.zeros_like(x0)
        s.t = 0
        s.x_prev1 = s.x.copy()
        s.v_prev1 = s.v.copy()
        s.x_prev2 = s.x.copy()
        s.v_prev2 = s.v.copy()
        s.x_prev3 = s.x.copy()
        s.v_prev3 = s.v.copy()
        return s
    
    