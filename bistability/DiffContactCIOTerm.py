"""
Contact Invariant Optimization (CIO) for IPC-style differentiable simulation.

The DOF vector is augmented to z = [x; d] where:
    x : (n_x, 1) physical vertex positions
    d : (n_d, 1) auxiliary per-vertex signed distances

The Newton solver at each timestep minimizes:
    min_{x,d}  E_inertia(x) + E_elastic(x) + k * sum b(d_i)
               + gamma/2 * sum (d_i - phi_i(x))^2

The inertial / BDF2 terms only act on x (d has zero mass and equilibrates
algebraically each timestep).

Classes
-------
DiffContactCIOTerm
    Barrier energy from auxiliary distance d.  Only contributes to the d-block
    of the augmented system (grad_d, hess_dd).

DiffContactCIOAlignmentTerm
    Quadratic penalty aligning d with the true signed distance phi(x).
    Contributes to both x and d blocks, including cross terms hess_xd.

AugmentedDiffModel
    Wraps a set of x-only terms and CIO (x,d)-terms.  Presents the same
    interface as DiffModel (gradient_x, hess_xx, etc.) but operates on the
    augmented DOF vector z = [x; d].

AugmentedBDF2
    Wraps DiffBDF2 to handle the augmented DOF vector.  The mass matrix is
    padded with zeros for the d block.
"""

import numpy as np
import scipy as sp
import simkit as sk

from .DiffEnergies import DiffEnergyTerm
from .Energies import BarrierFunctionType


# =========================================================================
# CIO Barrier Term — energy from auxiliary distance d
# =========================================================================

class DiffContactCIOTerm(DiffEnergyTerm):
    """
    Barrier contact energy evaluated at auxiliary distances d.

        E(d) = sum_i  k * b(d_i)

    This term lives in the d-block only.  It has no dependence on x.
    The AugmentedDiffModel will place its contributions in the correct
    block of the augmented gradient / Hessian.

    Expected params:
        k    : contact stiffness (scalar)
        beta : damping stiffness (scalar, optional)
    
    The auxiliary distance d is passed as a separate argument (not in params)
    by the AugmentedDiffModel.
    """

    SUPPORTED_PARAMS = ["k", "beta"]

    def __init__(self, X, E, h,
                 BarrierFunctionType=BarrierFunctionType.CUBIC):
        self.X = X
        self.E = E
        self.h = h
        self.dim = X.shape[1]
        self.n_verts = X.shape[0]

        if BarrierFunctionType == BarrierFunctionType.CUBIC:
            self.b_func = sk.energies.barrier_energies.cubic_barrier_energy
            self.db_func = sk.energies.barrier_energies.cubic_barrier_gradient
            self.d2b_func = sk.energies.barrier_energies.cubic_barrier_hessian

    def per_timestep_precomp(self, x, d, v, t, params):
        """Store previous d for damping."""
        self.d_prev = d.copy().reshape(-1)

    def value(self, x, d, v, params):
        k = params['k']
        beta = params.get('beta', 0)
        d_flat = d.reshape(-1)

        e = k * self.b_func(d_flat, 0).reshape(-1)

        total = e.sum()
        if beta != 0:
            total += self._damping_energy(d_flat, self.d_prev, beta)
        return float(total)

    # --- d derivatives ---
    def grad_d(self, x, d, v, params):
        k = params['k']
        beta = params.get('beta', 0)
        d_flat = d.reshape(-1)

        g = k * self.db_func(d_flat, 0).reshape(-1, 1)

        if beta != 0:
            g += self._damping_gradient(d_flat, self.d_prev, beta)
        return g

    def hess_dd(self, x, d, v, params):
        k = params['k']
        beta = params.get('beta', 0)
        d_flat = d.reshape(-1)

        h_diag = k * self.d2b_func(d_flat, 0).reshape(-1)

        if beta != 0:
            h_diag = h_diag + self._damping_hessian(d_flat, self.d_prev, beta)

        # PSD project: clamp negative diagonal entries to zero
        h_diag = np.maximum(h_diag, 0.0)
        return sp.sparse.diags(h_diag)

    # --- x derivatives (all zero) ---
    def grad_x(self, x, d, v, params):
        return np.zeros((x.shape[0], 1))

    def hess_xx(self, x, d, v, params):
        n = x.shape[0]
        return sp.sparse.csr_matrix((n, n))

    def hess_xd(self, x, d, v, params):
        return sp.sparse.csr_matrix((x.shape[0], d.shape[0]))

    # --- param derivatives ---
    def hess_xparams(self, x, d, v, params):
        res = {}
        res['k'] = np.zeros((x.shape[0], 1))
        if 'beta' in params and params['beta'] != 0:
            res['beta'] = np.zeros((x.shape[0], 1))
        return res

    def hess_dparams(self, x, d, v, params):
        """d^2E / (dd dparams) — needed for adjoint through d block."""
        k = params['k']
        beta = params.get('beta', 0)
        d_flat = d.reshape(-1)

        res = {}
        # dE/dd = k * b'(d), so d^2E/(dd dk) = b'(d)
        res['k'] = self.db_func(d_flat, 0).reshape(-1, 1)
        if beta != 0:
            active = (d_flat < 0) & (self.d_prev < 0)
            damp_grad = np.zeros_like(d_flat)
            damp_grad[active] = 2.0 * (d_flat[active] - self.d_prev[active]) / self.h**2
            res['beta'] = damp_grad.reshape(-1, 1)
        return res

    def hess_vparams(self, x, d, v, params):
        res = {}
        res['k'] = np.zeros((x.shape[0], 1))
        if 'beta' in params and params['beta'] != 0:
            res['beta'] = np.zeros((x.shape[0], 1))
        return res

    # --- no x_prev dependence ---
    def grad_x_prev(self, x, d, v, params):
        return 0

    def hess_x_xprev(self, x, d, v, params):
        return 0

    # --- damping helpers ---
    def _damping_energy(self, d, d_prev, beta):
        active = (d < 0) & (d_prev < 0)
        e = np.zeros_like(d)
        e[active] = (d[active] - d_prev[active]) ** 2
        return float(beta * e.sum() / self.h**2)

    def _damping_gradient(self, d, d_prev, beta):
        active = (d < 0) & (d_prev < 0)
        g = np.zeros_like(d)
        g[active] = 2.0 * (d[active] - d_prev[active])
        return (beta * g / self.h**2).reshape(-1, 1)

    def _damping_hessian(self, d, d_prev, beta):
        active = (d < 0) & (d_prev < 0)
        h = np.zeros_like(d)
        h[active] = 2.0
        return beta * h / self.h**2


# =========================================================================
# CIO Alignment Term — penalty aligning d with phi(x)
# =========================================================================

class DiffContactCIOAlignmentTerm(DiffEnergyTerm):
    """
    Quadratic penalty aligning auxiliary d with true signed distance phi(x):

        E(x, d) = 0.5 * gamma * sum_i (d_i - phi_i(x))^2

    Contributes to x-block, d-block, and xd cross-terms.

    Expected params:
        gamma : penalty weight (scalar, annealed over outer iterations)
        <collider_name> : collider params dict (e.g. 'plane': {'p': ..., 'n': ...})
    """

    SUPPORTED_PARAMS = ["gamma"]

    def __init__(self, X, E, h, colliders,
                 BarrierFunctionType=BarrierFunctionType.CUBIC):
        self.X = X
        self.E = E
        self.h = h
        self.dim = X.shape[1]
        self.n_verts = X.shape[0]
        self.colliders = colliders

    def per_timestep_precomp(self, x, d, v, t, params):
        self.x0 = x.copy()

    # -----------------------------------------------------------------
    # Signed distance helpers
    # -----------------------------------------------------------------
    def _get_phi(self, x, params):
        """True signed distance phi(x) and gradient dphi/dx per vertex."""
        X2d = x.reshape(-1, self.dim)
        d_all, dx_all = [], []
        for name, collider in self.colliders:
            cp = params[name]
            d_all.append(collider.get_primitive_signed_distance(X2d, cp).reshape(-1))
            dx_all.append(collider.get_primitive_signed_distance_gradient(X2d, cp))

        if len(d_all) == 1:
            return d_all[0], dx_all[0]
        d_stack = np.stack(d_all, axis=0)
        closest = np.argmin(d_stack, axis=0)
        phi = d_stack[closest, np.arange(self.n_verts)]
        dx_stack = np.stack(dx_all, axis=0)
        dphi = dx_stack[closest, np.arange(self.n_verts), :]
        return phi, dphi

    def _get_d2phi(self, x, params):
        """Hessian d^2 phi / dx^2, shape (n_verts, dim, dim)."""
        X2d = x.reshape(-1, self.dim)
        d_all, d2x_all = [], []
        for name, collider in self.colliders:
            cp = params[name]
            d_all.append(collider.get_primitive_signed_distance(X2d, cp).reshape(-1))
            d2x_all.append(collider.get_primitive_signed_distance_hessian(X2d, cp))

        if len(d_all) == 1:
            return d2x_all[0]
        d_stack = np.stack(d_all, axis=0)
        closest = np.argmin(d_stack, axis=0)
        d2x_stack = np.stack(d2x_all, axis=0)
        return d2x_stack[closest, np.arange(self.n_verts), :, :]

    # -----------------------------------------------------------------
    # Energy
    # -----------------------------------------------------------------
    def value(self, x, d, v, params):
        gamma = params['gamma']
        phi, _ = self._get_phi(x, params)
        r = d.reshape(-1) - phi
        return float(0.5 * gamma * np.sum(r ** 2))

    # -----------------------------------------------------------------
    # x derivatives
    # -----------------------------------------------------------------
    def grad_x(self, x, d, v, params):
        """dE/dx = -gamma * (d - phi(x)) * dphi/dx"""
        gamma = params['gamma']
        phi, dphi = self._get_phi(x, params)
        r = d.reshape(-1) - phi  # (n_verts,)
        g = -gamma * r[:, None] * dphi  # (n_verts, dim)
        return g.reshape(-1, 1)

    def hess_xx(self, x, d, v, params):
        """
        d^2E/dx^2 = gamma * [dphi dphi^T  -  (d-phi) d^2phi/dx^2]
        per vertex, block diagonal.
        """
        gamma = params['gamma']
        phi, dphi = self._get_phi(x, params)
        d2phi = self._get_d2phi(x, params)
        r = d.reshape(-1) - phi

        # (n_verts, dim, dim) each
        term1 = dphi[:, :, None] * dphi[:, None, :]
        term2 = r[:, None, None] * d2phi
        H = gamma * (term1 - term2)
        H = sk.psd_project(H)
        return sp.sparse.block_diag(H)

    def grad_x_prev(self, x, d, v, params):
        return 0

    def hess_x_xprev(self, x, d, v, params):
        return 0

    # -----------------------------------------------------------------
    # d derivatives
    # -----------------------------------------------------------------
    def grad_d(self, x, d, v, params):
        """dE/dd = gamma * (d - phi(x))"""
        gamma = params['gamma']
        phi, _ = self._get_phi(x, params)
        r = d.reshape(-1) - phi
        return (gamma * r).reshape(-1, 1)

    def hess_dd(self, x, d, v, params):
        """d^2E/dd^2 = gamma * I"""
        gamma = params['gamma']
        n_d = d.shape[0]
        return gamma * sp.sparse.eye(n_d)

    # -----------------------------------------------------------------
    # Cross term xd
    # -----------------------------------------------------------------
    def hess_xd(self, x, d, v, params):
        """
        d^2E/(dx dd):  For vertex i,
            d(grad_x_i)/dd_i = -gamma * dphi_i
        This is a sparse (n_x, n_d) matrix.
        """
        gamma = params['gamma']
        _, dphi = self._get_phi(x, params)  # (n_verts, dim)

        # Build sparse (n_verts * dim, n_verts) matrix
        n_x = self.n_verts * self.dim
        n_d = self.n_verts
        rows = []
        cols = []
        vals = []
        for i in range(self.n_verts):
            for di in range(self.dim):
                rows.append(i * self.dim + di)
                cols.append(i)
                vals.append(-gamma * dphi[i, di])
        return sp.sparse.csr_matrix((vals, (rows, cols)), shape=(n_x, n_d))

    # -----------------------------------------------------------------
    # Param derivatives
    # -----------------------------------------------------------------
    def hess_xparams(self, x, d, v, params):
        gamma = params['gamma']
        phi, dphi = self._get_phi(x, params)
        r = d.reshape(-1) - phi

        res = {}
        # d^2E/(dx dgamma) = grad_x / gamma
        g_compact = -r[:, None] * dphi  # (n_verts, dim)
        res['gamma'] = g_compact.reshape(-1, 1)

        # Collider param derivatives
        for name, collider in self.colliders:
            cp = params[name]
            X2d = x.reshape(-1, self.dim)
            d_col = collider.get_primitive_signed_distance(X2d, cp).reshape(-1)
            dphi_col = collider.get_primitive_signed_distance_gradient(X2d, cp)
            d2phi_dxdp = collider.get_primitive_signed_distance_hessian_wrt_x_and_params(X2d, cp)
            dd_dp = collider.get_primitive_signed_distance_gradient_wrt_params(X2d, cp)
            r_col = d.reshape(-1) - d_col

            for pname in collider.SUPPORTED_PARAMS:
                ddp = dd_dp[pname]           # (n_verts, param_dim)
                d2xp = d2phi_dxdp[pname]     # (n_verts, dim, param_dim)
                param_dim = ddp.shape[1]

                t1 = dphi_col[:, :, None] * ddp[:, None, :]
                t2 = r_col[:, None, None] * d2xp
                d2E = gamma * (t1 - t2)
                res[f"{name}.{pname}"] = d2E.reshape(-1, param_dim)

        return res

    def hess_dparams(self, x, d, v, params):
        """d^2E / (dd dparams)"""
        gamma = params['gamma']
        phi, _ = self._get_phi(x, params)
        r = d.reshape(-1) - phi

        res = {}
        # d^2E/(dd dgamma) = (d - phi)
        res['gamma'] = r.reshape(-1, 1)

        # d^2E/(dd_i d(collider_param)) = -gamma * dphi_i/d(param)
        for name, collider in self.colliders:
            cp = params[name]
            X2d = x.reshape(-1, self.dim)
            dd_dp = collider.get_primitive_signed_distance_gradient_wrt_params(X2d, cp)
            for pname in collider.SUPPORTED_PARAMS:
                ddp = dd_dp[pname]  # (n_verts, param_dim)
                res[f"{name}.{pname}"] = -gamma * ddp

        return res

    def hess_vparams(self, x, d, v, params):
        res = {}
        res['gamma'] = np.zeros((x.shape[0], 1))
        for name, collider in self.colliders:
            for pname in collider.SUPPORTED_PARAMS:
                cp = params[name]
                pval = cp[pname]
                pdim = pval.shape[0] if hasattr(pval, 'shape') else 1
                res[f"{name}.{pname}"] = np.zeros((x.shape[0], pdim))
        return res


# =========================================================================
# Augmented Model Wrapper
# =========================================================================

class AugmentedDiffModel:
    """
    Wraps x-only energy terms and CIO (x,d) terms into a unified model
    that operates on the augmented DOF vector z = [x; d].

    Presents the same interface as DiffModel so it can be used directly
    with AugmentedBDF2:
        gradient_x(z, v, params)   -> gradient w.r.t. z
        hess_xx(z, v, params)      -> Hessian w.r.t. z
        etc.

    x_terms : dict of {name: DiffEnergyTerm} — standard terms (springs, gravity, etc.)
    cio_terms : dict of {name: CIO term} — DiffContactCIOTerm, DiffContactCIOAlignmentTerm
    """

    def __init__(self, x_terms, cio_terms, n_x, n_d):
        self.x_terms = x_terms
        self.cio_terms = cio_terms
        self.n_x = n_x
        self.n_d = n_d
        self.n_z = n_x + n_d

    def _split_z(self, z):
        x = z[:self.n_x].reshape(-1, 1)
        d = z[self.n_x:].reshape(-1, 1)
        return x, d

    def _split_v(self, v_aug):
        """v_aug has same size as z but only the x-part is meaningful."""
        return v_aug[:self.n_x].reshape(-1, 1)

    # -----------------------------------------------------------------
    # Per-timestep precomputation
    # -----------------------------------------------------------------
    def per_timestep_precomp(self, z, v_aug, t, params):
        x, d = self._split_z(z)
        v = self._split_v(v_aug)

        for name, term in self.x_terms.items():
            p = params.get(name, {})
            term.per_timestep_precomp(x, v, t, p)

        for name, term in self.cio_terms.items():
            p = params.get(name, {})
            term.per_timestep_precomp(x, d, v, t, p)

    # -----------------------------------------------------------------
    # Value
    # -----------------------------------------------------------------
    def value(self, z, v_aug, params):
        x, d = self._split_z(z)
        v = self._split_v(v_aug)
        E = 0.0
        for name, term in self.x_terms.items():
            p = params.get(name, {})
            val = term.value(x, v, p)
            if val is not None:
                E += val
        for name, term in self.cio_terms.items():
            p = params.get(name, {})
            val = term.value(x, d, v, p)
            if val is not None:
                E += val
        return E

    # -----------------------------------------------------------------
    # Gradient w.r.t. z  (called as gradient_x by the integrator)
    # -----------------------------------------------------------------
    def gradient_x(self, z, v_aug, params):
        x, d = self._split_z(z)
        v = self._split_v(v_aug)

        g_x = np.zeros((self.n_x, 1))
        g_d = np.zeros((self.n_d, 1))

        for name, term in self.x_terms.items():
            p = params.get(name, {})
            gx = term.grad_x(x, v, p)
            if gx is not None and not isinstance(gx, (int, float)):
                g_x += np.asarray(gx).reshape(-1, 1)

        for name, term in self.cio_terms.items():
            p = params.get(name, {})
            gx = term.grad_x(x, d, v, p)
            if gx is not None and not isinstance(gx, (int, float)):
                g_x += np.asarray(gx).reshape(-1, 1)
            gd = term.grad_d(x, d, v, p)
            if gd is not None and not isinstance(gd, (int, float)):
                g_d += np.asarray(gd).reshape(-1, 1)

        return np.vstack([g_x, g_d])

    # -----------------------------------------------------------------
    # Gradient w.r.t. v  (called as gradient_v by the integrator)
    # -----------------------------------------------------------------
    def gradient_v(self, z, v_aug, params):
        x, d = self._split_z(z)
        v = self._split_v(v_aug)

        g_v = np.zeros((self.n_x, 1))

        for name, term in self.x_terms.items():
            p = params.get(name, {})
            if hasattr(term, 'grad_v'):
                gv = term.grad_v(x, v, p)
                if gv is not None and not isinstance(gv, (int, float)):
                    g_v += np.asarray(gv).reshape(-1, 1)

        # d block has no velocity dependence
        g_v_d = np.zeros((self.n_d, 1))
        return np.vstack([g_v, g_v_d])

    # -----------------------------------------------------------------
    # Hessian zz  (called as hess_xx by the integrator)
    # -----------------------------------------------------------------
    def hess_xx(self, z, v_aug, params):
        x, d = self._split_z(z)
        v = self._split_v(v_aug)

        # Accumulate x-x block
        Hxx = sp.sparse.csr_matrix((self.n_x, self.n_x))
        Hdd = sp.sparse.csr_matrix((self.n_d, self.n_d))
        Hxd = sp.sparse.csr_matrix((self.n_x, self.n_d))

        for name, term in self.x_terms.items():
            p = params.get(name, {})
            H = term.hess_xx(x, v, p)
            if H is not None and not isinstance(H, (int, float)):
                Hxx = Hxx + H

        for name, term in self.cio_terms.items():
            p = params.get(name, {})
            H = term.hess_xx(x, d, v, p)
            if H is not None and not isinstance(H, (int, float)):
                Hxx = Hxx + H
            H = term.hess_dd(x, d, v, p)
            if H is not None and not isinstance(H, (int, float)):
                Hdd = Hdd + H
            H = term.hess_xd(x, d, v, p)
            if H is not None and not isinstance(H, (int, float)):
                Hxd = Hxd + H

        # Assemble augmented Hessian
        #  [ Hxx  Hxd ]
        #  [ Hxd' Hdd ]
        top = sp.sparse.hstack([Hxx, Hxd])
        bot = sp.sparse.hstack([Hxd.T, Hdd])
        return sp.sparse.vstack([top, bot]).tocsc()

    # -----------------------------------------------------------------
    # Mixed Hessians involving v (called by integrator)
    # -----------------------------------------------------------------
    def _pad_xx_to_zz(self, Hxx_block):
        """Pad an (n_x, n_x) sparse matrix to (n_z, n_z) with zeros."""
        Z_xd = sp.sparse.csr_matrix((self.n_x, self.n_d))
        Z_dx = sp.sparse.csr_matrix((self.n_d, self.n_x))
        Z_dd = sp.sparse.csr_matrix((self.n_d, self.n_d))
        top = sp.sparse.hstack([Hxx_block, Z_xd])
        bot = sp.sparse.hstack([Z_dx, Z_dd])
        return sp.sparse.vstack([top, bot]).tocsc()

    def hess_xv(self, z, v_aug, params):
        """d^2E / (dz dv) — only x-terms contribute to the x-x block."""
        x, d = self._split_z(z)
        v = self._split_v(v_aug)

        Hxv = sp.sparse.csr_matrix((self.n_x, self.n_x))
        for name, term in self.x_terms.items():
            p = params.get(name, {})
            if hasattr(term, 'hess_xv'):
                H = term.hess_xv(x, v, p)
                if H is not None and not isinstance(H, (int, float)):
                    Hxv = Hxv + H
        return self._pad_xx_to_zz(Hxv)

    def hess_vx(self, z, v_aug, params):
        x, d = self._split_z(z)
        v = self._split_v(v_aug)

        Hvx = sp.sparse.csr_matrix((self.n_x, self.n_x))
        for name, term in self.x_terms.items():
            p = params.get(name, {})
            if hasattr(term, 'hess_vx'):
                H = term.hess_vx(x, v, p)
                if H is not None and not isinstance(H, (int, float)):
                    Hvx = Hvx + H
        return self._pad_xx_to_zz(Hvx)

    def hess_vv(self, z, v_aug, params):
        x, d = self._split_z(z)
        v = self._split_v(v_aug)

        Hvv = sp.sparse.csr_matrix((self.n_x, self.n_x))
        for name, term in self.x_terms.items():
            p = params.get(name, {})
            if hasattr(term, 'hess_vv'):
                H = term.hess_vv(x, v, p)
                if H is not None and not isinstance(H, (int, float)):
                    Hvv = Hvv + H
        return self._pad_xx_to_zz(Hvv)

    # -----------------------------------------------------------------
    # hess_x_xprev  (for BDF2 adjoint — cached state derivatives)
    # -----------------------------------------------------------------
    def hess_x_xprev(self, z, v_aug, params):
        x, d = self._split_z(z)
        v = self._split_v(v_aug)

        Hxp = sp.sparse.csr_matrix((self.n_x, self.n_x))
        any_nonzero = False

        for name, term in self.x_terms.items():
            p = params.get(name, {})
            H = term.hess_x_xprev(x, v, p)
            if H is not None and not isinstance(H, (int, float)):
                Hxp = Hxp + H
                any_nonzero = True

        for name, term in self.cio_terms.items():
            p = params.get(name, {})
            H = term.hess_x_xprev(x, d, v, p)
            if H is not None and not isinstance(H, (int, float)):
                Hxp = Hxp + H
                any_nonzero = True

        if not any_nonzero:
            return 0

        return self._pad_xx_to_zz(Hxp)

    # -----------------------------------------------------------------
    # hess_xparams  (for adjoint — param derivatives)
    # -----------------------------------------------------------------
    def hess_xparams(self, z, v_aug, params):
        """
        d^2E / (dz dparams).
        Returns dict of {param_key: (n_z, param_dim) array}.
        """
        x, d = self._split_z(z)
        v = self._split_v(v_aug)

        res = {}

        for name, term in self.x_terms.items():
            p = params.get(name, {})
            hxp = term.hess_xparams(x, v, p)
            if hxp is not None:
                for key, val in hxp.items():
                    full_key = f"{name}.{key}"
                    val = np.asarray(val)
                    # Pad: (n_x, pdim) -> (n_z, pdim)
                    padded = np.vstack([val, np.zeros((self.n_d, val.shape[1]))])
                    res[full_key] = padded

        for name, term in self.cio_terms.items():
            p = params.get(name, {})
            # x-param cross terms
            hxp = term.hess_xparams(x, d, v, p)
            # d-param cross terms
            hdp = term.hess_dparams(x, d, v, p)

            if hxp is not None:
                for key, val in hxp.items():
                    full_key = f"{name}.{key}"
                    val_x = np.asarray(val)
                    val_d = np.zeros((self.n_d, val_x.shape[1]))
                    if hdp is not None and key in hdp:
                        val_d = np.asarray(hdp[key])
                    padded = np.vstack([val_x, val_d])
                    if full_key in res:
                        res[full_key] = res[full_key] + padded
                    else:
                        res[full_key] = padded

            # Any d-param keys not already covered by hxp
            if hdp is not None:
                for key, val in hdp.items():
                    full_key = f"{name}.{key}"
                    if full_key not in res:
                        val_d = np.asarray(val)
                        val_x = np.zeros((self.n_x, val_d.shape[1]))
                        res[full_key] = np.vstack([val_x, val_d])

        return res

    # -----------------------------------------------------------------
    # hess_vparams  (for adjoint)
    # -----------------------------------------------------------------
    def hess_vparams(self, z, v_aug, params):
        x, d = self._split_z(z)
        v = self._split_v(v_aug)

        res = {}

        for name, term in self.x_terms.items():
            p = params.get(name, {})
            hvp = term.hess_vparams(x, v, p)
            if hvp is not None:
                for key, val in hvp.items():
                    full_key = f"{name}.{key}"
                    val = np.asarray(val)
                    padded = np.vstack([val, np.zeros((self.n_d, val.shape[1]))])
                    res[full_key] = padded

        for name, term in self.cio_terms.items():
            p = params.get(name, {})
            hvp = term.hess_vparams(x, d, v, p)
            if hvp is not None:
                for key, val in hvp.items():
                    full_key = f"{name}.{key}"
                    val = np.asarray(val)
                    padded = np.vstack([val, np.zeros((self.n_d, val.shape[1]))])
                    if full_key in res:
                        res[full_key] = res[full_key] + padded
                    else:
                        res[full_key] = padded

        return res



from .BDF2 import BDF2State
        
# =========================================================================
# Augmented BDF2 Wrapper
# =========================================================================

class AugmentedBDF2:
    """
    Wraps DiffBDF2 to handle augmented DOF vector z = [x; d].

    The mass matrix is padded with zeros for the d-block.  BDF2 inertial
    terms only affect x; the d-block is purely algebraic (no inertia).

    The velocity for d is always zero (d has no dynamics).
    """

    def __init__(self, inner_bdf2, n_x, n_d):
        """
        Args:
            inner_bdf2 : DiffBDF2 instance (operates on x only)
            n_x : number of physical DOFs (len of x vector)
            n_d : number of auxiliary distance DOFs
        """
        self.inner = inner_bdf2
        self.h = inner_bdf2.h
        self.n_x = n_x
        self.n_d = n_d
        self.n_z = n_x + n_d

        # Augmented mass matrix: M for x, 0 for d
        M_x = inner_bdf2.M
        Z_xd = sp.sparse.csr_matrix((n_x, n_d))
        Z_dx = sp.sparse.csr_matrix((n_d, n_x))
        Z_dd = sp.sparse.csr_matrix((n_d, n_d))
        self.M = sp.sparse.bmat([[M_x, Z_xd],
                                  [Z_dx, Z_dd]]).tocsc()

    def _split_z(self, z):
        return z[:self.n_x], z[self.n_x:]

    def _join_z(self, x_part, d_part):
        return np.vstack([np.asarray(x_part).reshape(-1, 1),
                          np.asarray(d_part).reshape(-1, 1)])

    # -----------------------------------------------------------------
    # Velocity computation
    # -----------------------------------------------------------------
    def compute_v(self, z_new, state):
        """BDF2 velocity for x part, zero for d part."""
        x_new = z_new[:self.n_x]

        x_state = BDF2State()
        x_state.x = state.x[:self.n_x]
        x_state.x_prev = state.x_prev[:self.n_x]
        x_state.v = state.v[:self.n_x]
        x_state.v_prev = state.v_prev[:self.n_x]

        v_x = self.inner.compute_v(x_new, x_state)
        v_d = np.zeros((self.n_d, 1))
        return self._join_z(v_x, v_d)

    def compute_v_new(self, z_new, z, z_prev):
        """BDF2 velocity for x part, zero for d part."""
        v_x = self.inner.compute_v_new(
            z_new[:self.n_x], z[:self.n_x], z_prev[:self.n_x])
        v_d = np.zeros((self.n_d, 1))
        return self._join_z(v_x, v_d)

    # -----------------------------------------------------------------
    # Residual
    # -----------------------------------------------------------------
    def residual(self, z_new, state, model, params):
        """
        Augmented residual:
            R_x = inertial(x) + h^2 * (dE/dx + dv/dx * dE/dv)
            R_d = h^2 * dE/dd     (no inertia for d)
        """
        h = self.h

        v_aug = self.compute_v(z_new, state)

        # Inertial: M_aug @ (0.5 * h * (3 v_new - 4 v_n + v_nm1))
        # d block of M is zero, so d rows of inertial are zero
        inertial = self.M @ (0.5 * h * (3.0 * v_aug
                                          - 4.0 * state.v.reshape(-1, 1)
                                          + state.v_prev.reshape(-1, 1)))

        dv_dx = 3.0 / (2.0 * h)
        force_x = model.gradient_x(z_new, v_aug, params)
        force_v = model.gradient_v(z_new, v_aug, params)
        force = force_x + dv_dx * force_v

        return inertial + h * h * force

    # -----------------------------------------------------------------
    # Jacobian
    # -----------------------------------------------------------------
    def jacobian(self, z_new, state, model, params):
        h = self.h

        v_aug = self.compute_v(z_new, state)

        H_xx = model.hess_xx(z_new, v_aug, params)
        H_xv = model.hess_xv(z_new, v_aug, params)
        H_vx = model.hess_vx(z_new, v_aug, params)
        H_vv = model.hess_vv(z_new, v_aug, params)

        dv_dx = 3.0 / (2.0 * h)

        # (9/4) * M_aug: d rows are zero since M_d = 0
        J_inertial = (9.0 / 4.0) * self.M

        K_eff = (H_xx
                 + dv_dx * H_vx
                 + H_xv * dv_dx
                 + dv_dx * dv_dx * H_vv)

        J = J_inertial + h * h * K_eff
        return J.tocsc()

    # -----------------------------------------------------------------
    # State management
    # -----------------------------------------------------------------
    def update_state(self, z_new, state):
        v_aug = self.compute_v(z_new, state)

        state.x_prev = state.x.copy()
        state.v_prev = state.v.copy()
        state.x = z_new.copy().reshape(-1, 1) if z_new.ndim > 1 else z_new.copy()
        state.v = v_aug.reshape(-1, 1) if v_aug.ndim > 1 else v_aug.copy()
        state.t += self.h
        return state

    def rest_state(self, z0, v0=None):
        from .BDF2 import BDF2State
        s = BDF2State()
        s.x = z0.copy().reshape(-1, 1)
        s.v = v0.copy().reshape(-1, 1) if v0 is not None else np.zeros_like(z0).reshape(-1, 1)
        s.t = 0
        s.x_prev = s.x.copy()
        s.v_prev = s.v.copy()
        return s

    # -----------------------------------------------------------------
    # Adjoint: partial derivatives w.r.t. state
    # -----------------------------------------------------------------
    def partial_derivatives_wrt_state(self, z_new, state, model, params):
        h = self.h
        M = self.M

        v_aug = self.compute_v(z_new, state)
        dv_dx = 3.0 / (2.0 * h)

        # dR/dz_n
        dv_np1_dz_n = -2.0 / h
        dinertial_dz_n = -3.0 * M
        dforce_dv = (model.hess_xv(z_new, v_aug, params)
                     + dv_dx * model.hess_vv(z_new, v_aug, params))
        dR_dz_n = dinertial_dz_n + h**2 * dforce_dv * dv_np1_dz_n

        dR_cache = model.hess_x_xprev(z_new, v_aug, params)
        if not isinstance(dR_cache, (int, float)):
            dR_dz_n = dR_dz_n + h**2 * dR_cache

        # dR/dz_{n-1}
        dv_np1_dz_prev = 1.0 / (2.0 * h)
        dR_dz_prev = 3.0 / 4.0 * M + h**2 * dforce_dv * dv_np1_dz_prev

        # dR/dv_n
        dR_dv_n = -2.0 * h * M

        # dR/dv_{n-1}
        dR_dv_prev = 0.5 * h * M

        return dR_dz_n, dR_dz_prev, dR_dv_n, dR_dv_prev

    # -----------------------------------------------------------------
    # Adjoint: partial derivatives w.r.t. params
    # -----------------------------------------------------------------
    def partial_derivatives_wrt_params(self, z_new, state, model, params):
        h = self.h
        v_aug = self.compute_v(z_new, state)

        dR_dparams = {}
        d2E_dz_dp = model.hess_xparams(z_new, v_aug, params)
        d2E_dv_dp = model.hess_vparams(z_new, v_aug, params)

        dv_dx = 3.0 / (2.0 * h)

        for key in d2E_dz_dp.keys():
            assert key in d2E_dv_dp, f"Parameter {key} missing from hess_vparams"
            df_dp = d2E_dz_dp[key] + dv_dx * d2E_dv_dp[key]
            dR_dparams[key] = h * h * df_dp

        return dR_dparams