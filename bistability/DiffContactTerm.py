from .DiffEnergies import DiffEnergyTerm
import numpy as np
import scipy as sp
import simkit as sk


from .Energies import BarrierFunctionType

class ContactParameters:
    """Parameters for DiffContactTerm."""

    def __init__(self, k_contact, plane_x0, plane_normal):
        self.k_contact = k_contact
        self.plane_x0 = plane_x0
        self.plane_normal = plane_normal

    def items(self):
        return [
            ("k_contact", self.k_contact),
            ("plane_x0", self.plane_x0),
            ("plane_normal", self.plane_normal),
        ]



def damping_barrier_energy(d, d_prev):
    e = np.zeros(d.shape)
    crit = (d < 0) * (d_prev < 0)
    e[crit] = (d[crit] - d_prev[crit])**2
    return e.reshape(-1, 1)

def damping_barrier_gradient(d, d_prev):
    g = np.zeros(d.shape)
    crit = (d < 0) * (d_prev < 0)
    g[crit] = 2 * (d[crit] - d_prev[crit])
    return g.reshape(-1, 1)

def damping_barrier_gradient_wrt_prev(d, d_prev):
    g = np.zeros(d.shape)
    crit = (d < 0) * (d_prev < 0)
    g[crit] = -2 * (d[crit] - d_prev[crit])
    return g.reshape(-1, 1)

def damping_barrier_hessian(d, d_prev):
    h = np.zeros(d.shape)
    crit = (d < 0) * (d_prev < 0)
    h[crit] =  2 
    return h.reshape(-1, 1)


def damping_barrier_hessian_wrt_prev(d, d_prev):
    h = np.zeros(d.shape)
    crit = (d < 0) * (d_prev < 0)
    h[crit] = -2.0
    return h.reshape(-1, 1)

# =============================================================================
# CONTACT TERM - Uses colliders, receives flat params dict
# =============================================================================

class DiffContactTerm(DiffEnergyTerm):
    SUPPORTED_PARAMS = ["k", "beta"]
    
    def __init__(self, X, E, h, colliders, BarrierFunctionType=BarrierFunctionType.CUBIC):
        """
        Args:
            colliders: list of (name, DiffCollider) tuples
                       e.g., [('plane', DiffPlaneCollider()), ('sphere', DiffSphereCollider())]
        """
        self.X = X
        self.E = E
        self.h = h
        self.dim = X.shape[1]
        self.colliders = colliders  # List of (name, collider_obj) tuples
        
        if BarrierFunctionType == BarrierFunctionType.CUBIC:
            self.b_func = sk.energies.barrier_energies.cubic_barrier_energy
            self.db_func = sk.energies.barrier_energies.cubic_barrier_gradient
            self.d2b_func = sk.energies.barrier_energies.cubic_barrier_hessian
    
    def per_timestep_precomp(self, x, v, t, params):
        """
        params = {
            'plane': {'p': ..., 'n': ...},
            'sphere': {'center': ..., 'radius': ...},
            'k': ...,
            'beta': ...
        }
        """
        self.x0 = x.copy()
        self.v0 = v.copy()
        
        # Get signed distances for each collider
        self.ds_prev = []
        self.ds_prev_grad = []
        num_collisions = 0
        for name, collider in self.colliders:
            collider_params = params[name]
            d = collider.get_primitive_signed_distance(self.x0.reshape(-1, self.dim), collider_params)
            dx = collider.get_primitive_signed_distance_gradient(self.x0.reshape(-1, self.dim), collider_params)
            self.ds_prev.append(d)
            self.ds_prev_grad.append(dx)
            
            num_collisions += (d < 0).sum()
        self.num_collisions = num_collisions
        return
    
    
    
    
    def value(self, x, v, params):
        k = params['k']
        beta = params.get('beta', 0)
        
        e_density = np.zeros((x.shape[0]//self.dim, 1))
        
        for i, (name, collider) in enumerate(self.colliders):
            collider_params = params[name]
            d = collider.get_primitive_signed_distance(x.reshape(-1, self.dim), collider_params)
            
            e_i = k * self.b_func(d, 0)
            e_damping = beta * damping_barrier_energy(d, self.ds_prev[i]) / self.h**2
            e_density += e_i + e_damping
        
        return e_density.sum().item()
    
    def grad_x(self, x, v, params):
        k = params['k']
        beta = params.get('beta', 0)
        
        g_compact = np.zeros((x.shape[0] // self.dim, self.dim))
        
        for i, (name, collider) in enumerate(self.colliders):
            collider_params = params[name]
            d = collider.get_primitive_signed_distance(x.reshape(-1, self.dim), collider_params)
            dx = collider.get_primitive_signed_distance_gradient(x.reshape(-1, self.dim), collider_params)
            
            dEdd = k * self.db_func(d, 0)
            dEdd_damping = beta * damping_barrier_gradient(d, self.ds_prev[i]) / self.h**2
            g_compact += (dEdd + dEdd_damping) * dx
        
        return g_compact.reshape(-1, 1)
    
        
    def grad_x_prev(self, x, v, params):
        """dE/d(ds_prev) * d(ds_prev)/d(x_prev)"""
        beta = params.get('beta', 0)
        if beta == 0:
            return 0
        
        g_compact = np.zeros((x.shape[0] // self.dim, self.dim))
        
        for i, (name, collider) in enumerate(self.colliders):
            collider_params = params[name]
            d = collider.get_primitive_signed_distance(x.reshape(-1, self.dim), collider_params)
            
            # dE/d(ds_prev) — how energy changes with the cached previous distance
            dE_ddprev = beta * damping_barrier_gradient_wrt_prev(d, self.ds_prev[i]) / self.h**2
            
            # d(ds_prev)/d(x_prev) — stored from precompute
            ddprev_dxprev = self.ds_prev_grad[i]
            
            g_compact += dE_ddprev * ddprev_dxprev
        
        return g_compact.reshape(-1, 1)
    
    
    def hess_x_xprev(self, x, v, params):
        beta = params.get('beta', 0)
        if beta == 0:
            return 0
        
        H_compact = np.zeros((x.shape[0] // self.dim, self.dim, self.dim))
        
        for i, (name, collider) in enumerate(self.colliders):
            collider_params = params[name]
            d = collider.get_primitive_signed_distance(x.reshape(-1, self.dim), collider_params)
            dx = collider.get_primitive_signed_distance_gradient(x.reshape(-1, self.dim), collider_params)
            
            d2E_dd_ddprev = beta * damping_barrier_hessian_wrt_prev(d, self.ds_prev[i]) / self.h**2
            ddprev_dxprev = self.ds_prev_grad[i]
            
            # d2E is (n, 1), need (n, 1, 1) to broadcast with (n, dim, dim)
            H_compact += d2E_dd_ddprev[:, :, None] * (dx[:, :, None] * ddprev_dxprev[:, None, :])
        
        return sp.sparse.block_diag(H_compact)
    def hess_xx(self, x, v, params):
        k = params['k']
        beta = params.get('beta', 0)
        
        H_compact = np.zeros((x.shape[0]//self.dim, self.dim, self.dim))
        
        for i, (name, collider) in enumerate(self.colliders):
            collider_params = params[name]
            d = collider.get_primitive_signed_distance(x.reshape(-1, self.dim), collider_params)
            dx = collider.get_primitive_signed_distance_gradient(x.reshape(-1, self.dim), collider_params)
            d2x = collider.get_primitive_signed_distance_hessian(x.reshape(-1, self.dim), collider_params)
            
            d2Edd = k * self.d2b_func(d, 0)[:, None, :]
            d2Edd_damp = beta * damping_barrier_hessian(d, self.ds_prev[i])[:, None, :] / self.h**2
            dEdd = k * self.db_func(d, 0)
            dEdd_damp = beta * damping_barrier_gradient(d, self.ds_prev[i]) / self.h**2
            
            term_1 = (d2Edd + d2Edd_damp) * (dx[:, :, None] @ dx[:, None, :])
            term_2 = (dEdd[:, None, :] + dEdd_damp[:, None, :]) * d2x
            H_compact += term_1 + term_2
        
        H_compact = sk.psd_project(H_compact)
        return sp.sparse.block_diag(H_compact)
    
    def hess_xparams(self, x, v, params):
        k = params['k']
        beta = params.get('beta', 0)
        
        res = {}
        
        # 1. Derivatives w.r.t. k
        d2E_dxdk = np.zeros((x.shape[0], 1))
        for i, (name, collider) in enumerate(self.colliders):
            collider_params = params[name]
            d = collider.get_primitive_signed_distance(x.reshape(-1, self.dim), collider_params)
            dx = collider.get_primitive_signed_distance_gradient(x.reshape(-1, self.dim), collider_params)
            
            dEdd = self.db_func(d, 0)
            grad_contribution = (dEdd* dx).reshape(-1, 1)
            d2E_dxdk += grad_contribution
        
        res['k'] = d2E_dxdk
        
        # 2. Derivatives w.r.t. beta
        if beta != 0:
            d2E_dxdbeta = np.zeros((x.shape[0], 1))
            for i, (name, collider) in enumerate(self.colliders):
                collider_params = params[name]
                d = collider.get_primitive_signed_distance(x.reshape(-1, self.dim), collider_params)
                dx = collider.get_primitive_signed_distance_gradient(x.reshape(-1, self.dim), collider_params)
                
                dEdd_damping = damping_barrier_gradient(d, self.ds_prev[i]) / self.h**2
                grad_contribution = (dEdd_damping* dx).reshape(-1, 1)
                d2E_dxdbeta += grad_contribution
            
            res['beta'] = d2E_dxdbeta
        
        # 3. Derivatives w.r.t. collider parameters
        for i, (name, collider) in enumerate(self.colliders):
            collider_params = params[name]
            d = collider.get_primitive_signed_distance(x.reshape(-1, self.dim), collider_params)
            dx = collider.get_primitive_signed_distance_gradient(x.reshape(-1, self.dim), collider_params)
            
            dEdd = k * self.db_func(d, 0) + beta * damping_barrier_gradient(d, self.ds_prev[i]) / self.h**2
            d2Edd = k * self.d2b_func(d, 0) + beta * damping_barrier_hessian(d, self.ds_prev[i]) / self.h**2
            
            # Get derivatives w.r.t. collider params
            dd_dparams = collider.get_primitive_signed_distance_gradient_wrt_params(x.reshape(-1, self.dim), collider_params)
            d2d_dxdparams = collider.get_primitive_signed_distance_hessian_wrt_x_and_params(x.reshape(-1, self.dim), collider_params)
            
            for param_name in collider.SUPPORTED_PARAMS:
                dd_dparam = dd_dparams[param_name]
                d2d_dxdparam = d2d_dxdparams[param_name]
                
                # param_dim = dd_dparam.shape[1]
                # d2E_dx_dparam = np.zeros((x.shape[0], param_dim))
                
                # for vertex_idx in range(dx.shape[0]):
                #     for dim_idx in range(self.dim):
                #         row = vertex_idx * self.dim + dim_idx
                #         for param_idx in range(param_dim):
                #             term1 = d2Edd[vertex_idx] * dx[vertex_idx, dim_idx] * dd_dparam[vertex_idx, param_idx]
                #             term2 = dEdd[vertex_idx] * d2d_dxdparam[vertex_idx, dim_idx, param_idx]
                #             d2E_dx_dparam[row, param_idx] += term1 + term2
                            
                                
                param_dim = dd_dparam.shape[1]
                # term1: d2Edd[v] * dx[v,d] * dd_dparam[v,p]  -> (n_vertices, dim, param_dim)
                term1 = d2Edd[ :,  None] * dx[:, :, None] * dd_dparam[:, None, :]
                # term2: dEdd[v] * d2d_dxdparam[v,d,p]  -> (n_vertices, dim, param_dim)
                term2 = dEdd[:, None] * d2d_dxdparam
                d2E_dx_dparam = (term1 + term2).reshape(-1, param_dim)
                
                
                # Key: collider_name.param_name
                res[f"{name}.{param_name}"] = d2E_dx_dparam
        
        return res
    
    def hess_vparams(self, x, v, params):
        res = {}
        
        # k and beta
        res['k'] = np.zeros((x.shape[0], 1))
        if 'beta' in params and params['beta'] != 0:
            res['beta'] = np.zeros((x.shape[0], 1))
        
        # Collider params
        for name, collider in self.colliders:
            for param_name in collider.SUPPORTED_PARAMS:
                collider_params = params[name]
                param_value = collider_params[param_name]
                param_dim = param_value.shape[0] if hasattr(param_value, 'shape') else 1
                res[f"{name}.{param_name}"] = np.zeros((x.shape[0], param_dim))
        
        return res
    
    # =========================================================================
    # Reduced interface
    # =========================================================================
    
    def supports_reduced(self):
        return True
    
    def precompute_reduced(self, U, x_bar, **kwargs):
        """
        Expected kwargs:
            contact_vertices: (m,) array of vertex indices to check for contact.
                              If None, uses all vertices.
        """
        self.U = U
        self.x_bar = x_bar
        self.k_red = U.shape[1]
        
        contact_vertices = kwargs.get('contact_vertices', None)
        
        n_verts = x_bar.shape[0] // self.dim
        if contact_vertices is not None:
            self.cv = np.asarray(contact_vertices)
        else:
            self.cv = np.arange(n_verts)
        
        self.n_cv = len(self.cv)
        
        # Build row indices for contact vertices in the flattened (n*dim, 1) vector
        # vertex i -> rows [i*dim, i*dim+1, ..., i*dim+(dim-1)]
        self.cv_rows = np.concatenate([
            np.arange(i * self.dim, (i + 1) * self.dim) for i in self.cv
        ])
        
        # Submatrices for lifting contact vertices only
        # U_cv: (n_cv * dim, k) — maps reduced coords to contact vertex positions
        self.U_cv = U[self.cv_rows, :]
        # x_bar_cv: (n_cv * dim, 1)
        self.x_bar_cv = x_bar[self.cv_rows, :]
        
        # Also cache ds_prev indexing for per_timestep_precomp
        # ds_prev is (n_verts, 1), we need to index into it with self.cv
    
    def _lift_contact(self, z):
        """Lift reduced coords to contact vertex positions only. Returns (n_cv, dim)."""
        x_cv = (self.U_cv @ z + self.x_bar_cv).reshape(-1, self.dim)
        return x_cv
    
    def _get_cv_ds_prev(self, i):
        """Get previous signed distances for contact vertices only."""
        return self.ds_prev[i][self.cv]
    
    def _get_cv_ds_prev_grad(self, i):
        """Get previous signed distance gradients for contact vertices only."""
        return self.ds_prev_grad[i][self.cv]
    
    def reduced_value(self, z, zd, params):
        k = params['k']
        beta = params.get('beta', 0)
        
        x_cv = self._lift_contact(z)
        e_density = np.zeros((self.n_cv, 1))
        
        for i, (name, collider) in enumerate(self.colliders):
            collider_params = params[name]
            d = collider.get_primitive_signed_distance(x_cv, collider_params)
            e_i = k * self.b_func(d, 0)
            e_damping = beta * damping_barrier_energy(d, self._get_cv_ds_prev(i)) / self.h**2
            e_density += e_i + e_damping
        
        return e_density.sum().item()
    
    def reduced_grad_x(self, z, zd, params):
        k = params['k']
        beta = params.get('beta', 0)
        
        x_cv = self._lift_contact(z)
        g_compact = np.zeros((self.n_cv, self.dim))
        
        for i, (name, collider) in enumerate(self.colliders):
            collider_params = params[name]
            d = collider.get_primitive_signed_distance(x_cv, collider_params)
            dx = collider.get_primitive_signed_distance_gradient(x_cv, collider_params)
            dEdd = k * self.db_func(d, 0)
            dEdd_damping = beta * damping_barrier_gradient(d, self._get_cv_ds_prev(i)) / self.h**2
            g_compact += (dEdd + dEdd_damping) * dx
        
        # g_compact is (n_cv, dim) -> flatten to (n_cv * dim, 1), project with U_cv^T
        g_full_cv = g_compact.reshape(-1, 1)
        return self.U_cv.T @ g_full_cv
    
    def reduced_grad_x_prev(self, z, zd, params):
        beta = params.get('beta', 0)
        if beta == 0:
            return None
        
        x_cv = self._lift_contact(z)
        g_compact = np.zeros((self.n_cv, self.dim))
        
        for i, (name, collider) in enumerate(self.colliders):
            collider_params = params[name]
            d = collider.get_primitive_signed_distance(x_cv, collider_params)
            dE_ddprev = beta * damping_barrier_gradient_wrt_prev(d, self._get_cv_ds_prev(i)) / self.h**2
            ddprev_dxprev = self._get_cv_ds_prev_grad(i)
            g_compact += dE_ddprev * ddprev_dxprev
        
        g_full_cv = g_compact.reshape(-1, 1)
        return self.U_cv.T @ g_full_cv
    
    def reduced_hess_xx(self, z, zd, params):
        k = params['k']
        beta = params.get('beta', 0)
        
        x_cv = self._lift_contact(z)
        H_compact = np.zeros((self.n_cv, self.dim, self.dim))
        
        for i, (name, collider) in enumerate(self.colliders):
            collider_params = params[name]
            d = collider.get_primitive_signed_distance(x_cv, collider_params)
            dx = collider.get_primitive_signed_distance_gradient(x_cv, collider_params)
            d2x = collider.get_primitive_signed_distance_hessian(x_cv, collider_params)
            
            d2Edd = k * self.d2b_func(d, 0)[:, None, :]
            d2Edd_damp = beta * damping_barrier_hessian(d, self._get_cv_ds_prev(i))[:, None, :] / self.h**2
            dEdd = k * self.db_func(d, 0)
            dEdd_damp = beta * damping_barrier_gradient(d, self._get_cv_ds_prev(i)) / self.h**2
            
            term_1 = (d2Edd + d2Edd_damp) * (dx[:, :, None] @ dx[:, None, :])
            term_2 = (dEdd[:, None, :] + dEdd_damp[:, None, :]) * d2x
            H_compact += term_1 + term_2
        
        H_compact = sk.psd_project(H_compact)
        # Block-diagonal (n_cv*dim, n_cv*dim) then project: U_cv^T @ H @ U_cv -> (k, k)
        H_sparse = sp.sparse.block_diag(H_compact)
        return np.array(self.U_cv.T @ H_sparse @ self.U_cv)
    
    def reduced_hess_x_xprev(self, z, zd, params):
        beta = params.get('beta', 0)
        if beta == 0:
            return None
        
        x_cv = self._lift_contact(z)
        H_compact = np.zeros((self.n_cv, self.dim, self.dim))
        
        for i, (name, collider) in enumerate(self.colliders):
            collider_params = params[name]
            d = collider.get_primitive_signed_distance(x_cv, collider_params)
            dx = collider.get_primitive_signed_distance_gradient(x_cv, collider_params)
            d2E_dd_ddprev = beta * damping_barrier_hessian_wrt_prev(d, self._get_cv_ds_prev(i)) / self.h**2
            ddprev_dxprev = self._get_cv_ds_prev_grad(i)
            H_compact += d2E_dd_ddprev[:, :, None] * (dx[:, :, None] * ddprev_dxprev[:, None, :])
        
        H_sparse = sp.sparse.block_diag(H_compact)
        # Both left and right multiply by U_cv since x_prev uses same vertex set
        return np.array(self.U_cv.T @ H_sparse @ self.U_cv)


from enum import Enum

class DiffFrictionType(Enum):
    STICKING = "sticking"
    
class DiffFrictionTerm(DiffEnergyTerm):
    def __init__(self, X, E, dt, k_friction,  contact_term : DiffContactTerm,
                 friction_type : DiffFrictionType = DiffFrictionType.STICKING):
        self.k_friction = k_friction
        self.friction_type = friction_type
        self.contact_term = contact_term
        self.dt = dt
        self.X = X
        self.E = E
        self.dim = X.shape[1]
        
        
    def get_active_collision_info(self, x, params):
        n = x.shape[0] // self.dim
        collisions = []
        ds = []
        normals = []
        tangents = []
        collider_id = []
        for i, (name, collider) in enumerate(self.contact_term.colliders):
            collider_params = params.get(name, {})
            contacting_inds, d, normal, tangent = collider.get_active_collision_info(x.reshape(-1, self.dim), collider_params)
            num_contacts = contacting_inds.shape[0]
            if num_contacts > 0:
                collisions.append(contacting_inds)
                ds.append(d)
                normals.append(normal)
                tangents.append(tangent)
                collider_id.append(i)
        return collisions, ds, normals, tangents, collider_id
    
    
    def per_timestep_precomp(self, x, v, t, params):
        collisions, ds, normals, tangents, collider_id = self.get_active_collision_info(x, params)
        num_collisions = len(collisions)
        
        if num_collisions > 0:
            self.collisions_vec = np.concatenate(collisions, axis=0)
            
            self.ds_vec = np.concatenate(ds, axis=0)
            
            self.normals_vec = np.concatenate(normals, axis=0)
            self.tangents_vec = np.concatenate(tangents, axis=0)
                       
            # if there are two collisions on the same index in collisions_vec, only keep the one with the
            # deepest contact force
            unique_collisions_vec, unique_indices = np.unique(self.collisions_vec, return_index=True)
            self.ds_vec = self.ds_vec[unique_indices]
            self.normals_vec = self.normals_vec[unique_indices]
            self.tangents_vec = self.tangents_vec[unique_indices]
            self.collisions_vec = unique_collisions_vec
            self.num_collisions = self.collisions_vec.shape[0] 
            # compute lambda_n for each active contact
            db_dd = self.contact_term.db_func(self.ds_vec, 0) 
            lambda_n = - db_dd# * self.contact_term.k #/ (self.h**2)
            
            # if self.normal_force_type == NormalForceType.UNIT:
            self.lambda_n = lambda_n*0 + 1.0
            # else:
                # self.lambda_n = lambda_n

            S = sk.selection_matrix(self.collisions_vec, x.shape[0]//self.dim)
            Se = sp.sparse.kron(S, sp.sparse.identity(self.dim))
            
            T = sp.sparse.block_diag(self.tangents_vec[:, None, :])
            TS = T @ Se
            
            self.Tn = TS
        else:
            self.num_collisions = 0
            
    
        return
    
    def value(self, x, v, params):
        if self.num_collisions > 0:
            uk = (self.Tn @ v).reshape(-1, 1)
            e_friction=  0.5 * np.sum(self.k_friction * self.lambda_n * uk**2)*self.dt**2
            return e_friction
        else:
            return None
    
    def grad_v(self, x, v, params):
        if self.num_collisions > 0:
            uk = (self.Tn @ v).reshape(-1, 1)
            g_friction_per_contact = self.k_friction * self.lambda_n * uk *self.dt**2
            g_friction = self.Tn.T @ g_friction_per_contact 
            return g_friction
        else:
            return None

    def hess_vv(self, x, v, params):
        
        if self.num_collisions > 0:
            terms = np.identity(self.dim-1)
            terms = terms[None, :, :]
            hess =  self.k_friction * self.lambda_n[:, :, None] * (terms)*self.dt**2
            Q = sp.sparse.block_diag(hess)
            H_friction   = self.Tn.T @ Q @ self.Tn
            
            return H_friction
        else:
            return None