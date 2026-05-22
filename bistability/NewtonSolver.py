import numpy as np
import scipy as sp

from logging import getLogger
class NewtonSolver:
    def __init__(self, max_iter=20, tol=1e-6, ls_beta=0.5, ls_c=1e-4, verbose=False, do_line_search=True):
        self.max_iter = max_iter
        self.tol      = tol
        self.ls_beta  = ls_beta
        self.ls_c     = ls_c
        self.verbose  = verbose
        self.do_line_search = do_line_search

    def solve(self, x0, integrator, state, model):
        x = x0.copy()

        if self.verbose:
            logger = getLogger(__name__)
        for it in range(self.max_iter):
            R = integrator.residual(x, state, model)

            J = integrator.jacobian(x, state, model)

            # Solve J p = -R
            p = sp.sparse.linalg.spsolve(J.tocsc(), -R)
            p = p.reshape(-1, R.shape[1])

            # res_norm = np.linalg.norm(R)
            newton_decrement = np.abs(-R.T @ p)
            if newton_decrement < self.tol:
                break

            res_norm = np.linalg.norm(R)
            phi0 = 0.5 * R.T @ R
            
            # Line search on residual norm
            alpha = 1.0
            if self.do_line_search:
                while True:
                    x_trial = x + alpha * p
                    R_trial = integrator.residual(x_trial, state, model)
                    phi_trial = 0.5 * R_trial.T @ R_trial

                    if phi_trial <= phi0 + self.ls_c * alpha * (-res_norm**2):
                        break  # sufficient decrease

                    alpha *= self.ls_beta
                    if alpha < 1e-8:
                        break
                
            x = x + alpha * p


        if it == self.max_iter - 1:
            raise RuntimeError("Newton solver did not converge")
        if self.verbose:
            logger.info(f"Newton solver converged in {it} iterations")
        # print(f"Newton solver converged in {it} iterations")
        return x
        # raise RuntimeError("Newton did not converge")
        