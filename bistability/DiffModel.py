import numpy as np
import scipy as sp


# =============================================================================
# MODEL - Routes params to terms
# =============================================================================
class DiffModel:
    def __init__(self, terms_dict):
        """
        Args:
            terms_dict: dict mapping term names to term objects
                        e.g., {'mass_spring': mass_spring_term, 'contact': contact_term}
        """
        self.terms = terms_dict
    
    def per_timestep_precomp(self, x, v, t, params):
        """params = {'mass_spring': {...}, 'contact': {...}}"""
        for name, term in self.terms.items():
            if hasattr(term, 'per_timestep_precomp'):
                term.per_timestep_precomp(x, v, t, params[name])
    
    def energy(self, x, v, params):
        return sum(term.value(x, v, params[name]) for name, term in self.terms.items())
  
    def torch_energy(self, x, v, params):
        return sum(term.torch_value(x, v, params[name]) for name, term in self.terms.items())
    def gradient_x(self, x, v, params):
        g = 0 * x
        for name, term in self.terms.items():
            gx = term.grad_x(x, v, params[name])
            if gx is not None:
                g += gx
        return g
    
    def gradient_v(self, x, v, params):
        g = 0 * x
        for name, term in self.terms.items():
            gv = term.grad_v(x, v, params[name])
            if gv is not None:
                g += gv
        return g
    
    def gradient_x_prev(self, x, v, params):
        g = 0 * x
        for name, term in self.terms.items():
            gx_prev = term.grad_x_prev(x, v, params[name])
            if gx_prev is not None:
                g += gx_prev
        return g
    
    def gradient_v_prev(self, x, v, params):
        g = 0 * x
        for name, term in self.terms.items():
            gv_prev = term.grad_v_prev(x, v, params[name])
            if gv_prev is not None:
                g += gv_prev
        return g
    
    def hess_xx(self, x, v, params):
        H = sp.sparse.csc_matrix((x.shape[0], x.shape[0]))
        for name, term in self.terms.items():
            H_xx = term.hess_xx(x, v, params[name])
            if H_xx is not None:
                H = H + H_xx
        return H
    
    def hess_xv(self, x, v, params):
        H = sp.sparse.csc_matrix((x.shape[0], v.shape[0]))
        for name, term in self.terms.items():
            H_xv = term.hess_xv(x, v, params[name])
            if H_xv is not None:
                H = H + H_xv
        return H
    
    def hess_vx(self, x, v, params):
        H = sp.sparse.csc_matrix((v.shape[0], x.shape[0]))
        for name, term in self.terms.items():
            H_vx = term.hess_vx(x, v, params[name])
            if H_vx is not None:
                H = H + H_vx
        return H
    
    def hess_vv(self, x, v, params):
        H = sp.sparse.csc_matrix((v.shape[0], v.shape[0]))
        for name, term in self.terms.items():
            H_vv = term.hess_vv(x, v, params[name])
            if H_vv is not None:
                H = H + H_vv
        return H
    
    def hess_xparams(self, x, v, params):
        """Returns dict with keys like 'mass_spring.l0', 'contact.k', 'contact.plane.p'"""
        result = {}
        for term_name, term in self.terms.items():
            term_hess = term.hess_xparams(x, v, params[term_name])
            if term_hess is not None:
                for param_key, matrix in term_hess.items():
                    # Prepend term name to param key
                    full_key = f"{term_name}.{param_key}"
                    result[full_key] = matrix
        return result
    
    def hess_x_xprev(self, x, v, params):
        H = sp.sparse.csc_matrix((x.shape[0], x.shape[0]))
        for name, term in self.terms.items():
            H_x_xprev = term.hess_x_xprev(x, v, params[name])
            if H_x_xprev is not None:
                H = H + H_x_xprev
        return H
    
    def hess_x_vprev(self, x, v, params):
        H = sp.sparse.csc_matrix((x.shape[0], v.shape[0]))
        for name, term in self.terms.items():
            H_x_vprev = term.hess_x_vprev(x, v, params[name])
            if H_x_vprev is not None:
                H = H + H_x_vprev
        return H
    
    def hess_vparams(self, x, v, params):
        """Returns dict with keys like 'mass_spring.l0', 'contact.k', 'contact.plane.p'"""
        result = {}
        for term_name, term in self.terms.items():
            term_hess = term.hess_vparams(x, v, params[term_name])
            if term_hess is not None:
                for param_key, matrix in term_hess.items():
                    full_key = f"{term_name}.{param_key}"
                    result[full_key] = matrix
        return result
    
class ReducedDiffModel:
    def __init__(self, full_model: DiffModel, U, x_bar, reduction_config=None):
        """
        Args:
            reduction_config: dict mapping term names to kwargs for precompute_reduced.
                e.g., {
                    'neo_hookean': {
                        'cubature_indices': np.array([0, 5, 12, 30]),
                        'cubature_weights': np.array([1.2, 0.8, 1.5, 0.9]),
                    },
                    'contact': {
                        'contact_vertices': np.array([0, 1, 4, 7, 12]),
                    },
                }
        """
        self.full_model = full_model
        self.U = U
        self.UT = U.T
        self.x_bar = x_bar
        k = U.shape[1]
        self.k = k
        self.n = U.shape[0]
        
        if reduction_config is None:
            reduction_config = {}
        
        self.reduced_terms = {}
        self.fullspace_terms = {}
        
        for name, term in full_model.terms.items():
            if term.supports_reduced():
                term_kwargs = reduction_config.get(name, {})
                term.precompute_reduced(U, x_bar, **term_kwargs)
                self.reduced_terms[name] = term
            else:
                self.fullspace_terms[name] = term
    
    def _lift(self, z):
        return self.U @ z + self.x_bar
    
    def _lift_v(self, zd):
        return self.U @ zd

    def _need_full(self):
        return len(self.fullspace_terms) > 0

    def _full_xv(self, z, zd):
        """Lift both position and velocity to full space. Cache-friendly helper."""
        return self._lift(z), self._lift_v(zd)

    # =========================================================================
    # per-timestep precomputation
    # =========================================================================
    def per_timestep_precomp(self, z, zd, t, params):
        x, v = self._full_xv(z, zd)
        for name, term in self.full_model.terms.items():
            if hasattr(term, 'per_timestep_precomp'):
                term.per_timestep_precomp(x, v, t, params[name])

    # =========================================================================
    # Energy
    # =========================================================================
    def energy(self, z, zd, params):
        E = 0.0
        for name, term in self.reduced_terms.items():
            val = term.reduced_value(z, zd, params[name])
            if val is not None:
                E += val
        if self._need_full():
            x, v = self._full_xv(z, zd)
            for name, term in self.fullspace_terms.items():
                E += term.value(x, v, params[name])
        return E

    def torch_energy(self, z, zd, params):
        E = 0.0
        x, v = self._full_xv(z, zd)
        for name, term in self.fullspace_terms.items():
            E += term.torch_value(x, v, params[name])
        return E
    # =========================================================================
    # Gradients wrt current state (x, v)
    # =========================================================================
    def _accumulate_reduced_grad(self, z, zd, params, reduced_method_name):
        g = np.zeros((self.k, 1))
        for name, term in self.reduced_terms.items():
            fn = getattr(term, reduced_method_name, None)
            if fn is not None:
                gr = fn(z, zd, params[name])
                if gr is not None:
                    g += gr
        return g

    def _accumulate_fullspace_grad(self, x, v, params, full_method_name):
        g_full = np.zeros((self.n, 1))
        any_nonzero = False
        for name, term in self.fullspace_terms.items():
            fn = getattr(term, full_method_name, None)
            if fn is not None:
                gx = fn(x, v, params[name])
                if gx is not None:
                    g_full += gx
                    any_nonzero = True
        return g_full if any_nonzero else None

    def gradient_x(self, z, zd, params):
        g = self._accumulate_reduced_grad(z, zd, params, 'reduced_grad_x')
        if self._need_full():
            x, v = self._full_xv(z, zd)
            g_full = self._accumulate_fullspace_grad(x, v, params, 'grad_x')
            if g_full is not None:
                g += self.UT @ g_full
        return g

    def gradient_v(self, z, zd, params):
        g = self._accumulate_reduced_grad(z, zd, params, 'reduced_grad_v')
        if self._need_full():
            x, v = self._full_xv(z, zd)
            g_full = self._accumulate_fullspace_grad(x, v, params, 'grad_v')
            if g_full is not None:
                g += self.UT @ g_full
        return g

    # =========================================================================
    # Gradients wrt previous state (x_prev, v_prev)
    # =========================================================================
    def gradient_x_prev(self, z, zd, params):
        g = self._accumulate_reduced_grad(z, zd, params, 'reduced_grad_x_prev')
        if self._need_full():
            x, v = self._full_xv(z, zd)
            g_full = self._accumulate_fullspace_grad(x, v, params, 'grad_x_prev')
            if g_full is not None:
                g += self.UT @ g_full
        return g

    def gradient_v_prev(self, z, zd, params):
        g = self._accumulate_reduced_grad(z, zd, params, 'reduced_grad_v_prev')
        if self._need_full():
            x, v = self._full_xv(z, zd)
            g_full = self._accumulate_fullspace_grad(x, v, params, 'grad_v_prev')
            if g_full is not None:
                g += self.UT @ g_full
        return g

    # =========================================================================
    # Hessians — generic helpers
    # =========================================================================
    def _accumulate_reduced_hess(self, z, zd, params, reduced_method_name):
        H = np.zeros((self.k, self.k))
        for name, term in self.reduced_terms.items():
            fn = getattr(term, reduced_method_name, None)
            if fn is not None:
                Hr = fn(z, zd, params[name])
                if Hr is not None:
                    H += Hr
        return H

    def _accumulate_fullspace_hess(self, x, v, params, full_method_name, rows, cols):
        H_full = sp.sparse.csc_matrix((rows, cols))
        any_nonzero = False
        for name, term in self.fullspace_terms.items():
            fn = getattr(term, full_method_name, None)
            if fn is not None:
                Ht = fn(x, v, params[name])
                if Ht is not None:
                    H_full = H_full + Ht
                    any_nonzero = True
        return H_full if any_nonzero else None

    def _reduced_hess(self, z, zd, params, reduced_name, full_name,
                      U_left, U_right):
        """
        Combine precomputed reduced hessians with projected full-space hessians.
        
        U_left:  basis for the row space (U for x-derivatives, U for v-derivatives)
        U_right: basis for the col space
        """
        H = self._accumulate_reduced_hess(z, zd, params, reduced_name)
        if self._need_full():
            x, v = self._full_xv(z, zd)
            rows = U_left.shape[0]
            cols = U_right.shape[0]
            H_full = self._accumulate_fullspace_hess(x, v, params, full_name, rows, cols)
            if H_full is not None:
                H += np.array(U_left.T @ H_full @ U_right)
        return H

    # =========================================================================
    # Hessians wrt current state: xx, xv, vx, vv
    # =========================================================================
    def hess_xx(self, z, zd, params):
        return self._reduced_hess(z, zd, params,
                                  'reduced_hess_xx', 'hess_xx',
                                  self.U, self.U)

    def hess_xv(self, z, zd, params):
        return self._reduced_hess(z, zd, params,
                                  'reduced_hess_xv', 'hess_xv',
                                  self.U, self.U)

    def hess_vx(self, z, zd, params):
        return self._reduced_hess(z, zd, params,
                                  'reduced_hess_vx', 'hess_vx',
                                  self.U, self.U)

    def hess_vv(self, z, zd, params):
        return self._reduced_hess(z, zd, params,
                                  'reduced_hess_vv', 'hess_vv',
                                  self.U, self.U)

    # =========================================================================
    # Hessians wrt current x and previous state: x_xprev, x_vprev
    # =========================================================================
    def hess_x_xprev(self, z, zd, params):
        H = self._accumulate_reduced_hess(z, zd, params, 'reduced_hess_x_xprev')
        has_any = False
        if self._need_full():
            x, v = self._full_xv(z, zd)
            H_full = self._accumulate_fullspace_hess(x, v, params, 'hess_x_xprev',
                                                     self.n, self.n)
            if H_full is not None:
                H += np.array(self.UT @ H_full @ self.U)
                has_any = True
        # Check if reduced terms contributed
        if not has_any and np.allclose(H, 0):
            return 0
        return H

    def hess_x_vprev(self, z, zd, params):
        H = self._accumulate_reduced_hess(z, zd, params, 'reduced_hess_x_vprev')
        has_any = False
        if self._need_full():
            x, v = self._full_xv(z, zd)
            H_full = self._accumulate_fullspace_hess(x, v, params, 'hess_x_vprev',
                                                     self.n, self.n)
            if H_full is not None:
                H += np.array(self.UT @ H_full @ self.U)
                has_any = True
        if not has_any and np.allclose(H, 0):
            return 0
        return H

    # =========================================================================
    # Hessians wrt params (always project — params stay full-dimensional)
    # =========================================================================
    def hess_xparams(self, z, zd, params):
        x, v = self._full_xv(z, zd)
        result = self.full_model.hess_xparams(x, v, params)
        return {k: self.UT @ mat for k, mat in result.items()}

    def hess_vparams(self, z, zd, params):
        x, v = self._full_xv(z, zd)
        result = self.full_model.hess_vparams(x, v, params)
        return {k: self.UT @ mat for k, mat in result.items()}
    
    
