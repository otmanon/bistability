import numpy as np
import scipy as sp
class DiffNewtonSolver:
    def __init__(self, max_iter=20, tol=1e-6, ls_beta=0.5, ls_c=1e-4, do_line_search=True, verbose=False):
        self.max_iter = max_iter
        self.tol      = tol
        self.ls_beta  = ls_beta
        self.ls_c     = ls_c    
        self.do_line_search = do_line_search
        self.verbose = verbose

    def solve(self, x0, integrator, state, model, params, return_info=False):
        x = x0.copy()

        if return_info:
            info = {'g' : [], 'dx' : [], 'alphas' : [], 'iters' : -1, 'x': []}

        for it in range(self.max_iter):
            R = integrator.residual(x, state, model, params)

            J = integrator.jacobian(x, state, model, params)

            # Solve J p = -R
            if sp.sparse.issparse(J):
                p = sp.sparse.linalg.spsolve(J.tocsc(), -R)
            else:
                p = sp.linalg.solve(J, -R)
            p = p.reshape(-1, R.shape[1])

            # res_norm = np.linalg.norm(R)
            newton_decrement = (-R.T @ p)
            if newton_decrement < self.tol:
                if self.verbose:
                    print(f"Newton solver converged in {it} iterations with newton decrement {newton_decrement.item():.3e}")
                    
                break
            # Line search on residual norm
            alpha = 1.0

            res_norm = np.linalg.norm(R)
            phi0 = 0.5 * R.T @ R
            while True:
                x_trial = x + alpha * p
                R_trial = integrator.residual(x_trial, state, model, params)
                phi_trial = 0.5 * R_trial.T @ R_trial
            
                if phi_trial <= phi0 + self.ls_c * alpha * (-res_norm**2):
                    break  # sufficient decrease

                alpha *= self.ls_beta
                if alpha < 1e-8:
                    break
            # if self.do_line_search:
            #     energy0 = integrator.energy(x, state, model, params)
            #     while True:
            #         x_trial = x + alpha * p
            #         # R_trial = integrator.residual(x_trial, state, model, params)
            #         phi_trial = integrator.energy(x_trial, state, model, params)

            #         if phi_trial <= energy0 + 1e-8:
            #             break  # sufficient decrease

            #         alpha *= self.ls_beta
            #         if alpha < 1e-8:
            #             break
            # else:
            #     alpha = 1.0
            if return_info:
                info['g'].append(R)
                info['dx'].append(p)
                info['alphas'].append(alpha)
                info['iters'] = it
                info['x'].append(x)

            x = x + alpha * p

            if self.verbose:
                print(f"iters: {it}, newton_decrement: {newton_decrement.item():.3e}, res_norm: {res_norm.item():.3e},  alpha: {alpha:.3e}")
            # print(f"alpha: {alpha}")
        # print(f"Newton solver converged in {it} iterations")
        if it == self.max_iter - 1:
            print(f"Newton solver did not converge in {it} iterations")
        # else:
        #     print(f"Newton solver converged in {it} iterations")
        if return_info:
            return x, info
        else:
            return x
        # raise RuntimeError("Newton did not converge")
        