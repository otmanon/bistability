    
import simkit as sk
import scipy as sp
import numpy as np
from enum import Enum
from typing import List

class EnergyTerm:
    def value(self, x, v):
        return None
    
    def grad_x(self, x, v): 
        return None
    def grad_v(self, x, v):
        return None
    
    def hess_xx(self, x, v):
        return None
    def hess_xv(self, x, v):
        return None
    
    def hess_vx(self, x, v):
        return None
    
    def hess_vv(self, x, v):
        return None
    
    
    def per_timestep_precomp(self, x, v, t):
        return
    
class LinearTerm(EnergyTerm):
    def __init__(self, b):
        self.b = b
        
    def value(self, x, v):
        return self.b.T @ x
        
    def grad_x(self, x, v):
        return self.b
        
class GravityTerm(LinearTerm):
    def __init__(self, X, E, rho, ag=-9.8):
        b = -sk.gravity_force(X, E, rho, ag).reshape(-1, 1)
        super().__init__(b)

class QuadraticTerm(EnergyTerm):
    def __init__(self, Q, b):
        self.Q = Q
        self.b = b
        
    def value(self, x, v):
        return 0.5 * x.T @ self.Q @ x + self.b.T @ x
        
    def grad_x(self, x, v):
        return self.Q @ x + self.b
        
    def hess_xx(self, x, v):
        return self.Q
        
class QuadraticSoftPinningTerm(QuadraticTerm):
    def __init__(self, bI, bc, nv, gamma):
        self.bI = bI
        self.bc = bc
        Q, b = sk.dirichlet_penalty(bI, bc, nv, gamma)
        super().__init__(Q, b)
        

class DampingSpringTerm(EnergyTerm):
    def __init__(self, X, E, c, l0_dot: np.ndarray = None, w: np.ndarray = None, th: np.ndarray = None):
        if l0_dot is None:
            l0_dot = np.zeros((E.shape[0], 1))
        if w is None:
            w = np.ones((E.shape[0], 1)) * 1.0
        if th is None:
            th = np.ones((E.shape[0], 1)) * 1.0
        if c is None:
            c = np.ones((E.shape[0], 1)) * 1.0
        
        assert c.shape == (E.shape[0], 1), f"c should be shape {(E.shape[0], 1)}, got {c.shape}"
        assert l0_dot.shape == (E.shape[0], 1), f"l0_dot should be shape {(E.shape[0], 1)}, got {l0_dot.shape}"
        assert w.shape == (E.shape[0], 1), f"w should be shape {(E.shape[0], 1)}, got {w.shape}"
        assert th.shape == (E.shape[0], 1), f"th should be shape {(E.shape[0], 1)}, got {th.shape}"
        
        self.c = c
        self.X = X
        self.E = E
        self.l0_dot = l0_dot
        self.dim = X.shape[1]
        self.J = sk.edge_displacement_jacobian(X, E)
        self.Je = sp.sparse.kron(self.J, sp.sparse.identity(self.dim))
        self.dim = X.shape[1]
        self.J = sk.edge_displacement_jacobian(X, E)
        self.Je = sp.sparse.kron(self.J, sp.sparse.identity(self.dim))
        self.vol0 = sk.edge_lengths(X, E).reshape(-1, 1) * w * th
        
    def value(self, x, v):
        d = (self.Je @ v).reshape(-1, self.dim)
        l = np.linalg.norm(d, axis=1)[:, None]
        coeff = self.vol0 * self.c 
        e = 0.5 * np.sum(coeff * (l - self.l0_dot)**2)
        e = e.reshape(-1, 1)
    
        return e
        
    def grad_v(self, x, v):
        d = (self.Je @ v).reshape(-1, self.dim)
        
        l = np.linalg.norm(d, axis=1)[:, None]
        l[l < 1e-9] = 1e-9
        coeff = self.vol0 * self.c 
        
        dedd = np.zeros((d.shape[0], d.shape[1]))
        dedd = coeff * (l - self.l0_dot) * d / l
    
    
        g = self.Je.T @ dedd.reshape(-1, 1)
        return g
        
    def hess_vv(self, x, v):
        d = (self.Je @ v).reshape(-1, self.dim)
        # dedd = sk.energies.mass_springs_hessian_dd(d, self.c, self.vol0, self.l0_dot)
        
        l = np.linalg.norm(d, axis=1)[:, None]
        l[l < 1e-9] = 1e-9
        l3 = l**3
        ddT = d[ :, :, None] @ d[:, None, :]
        I = np.eye(d.shape[1])[None, :, :]
        term = I - self.l0_dot[:, None, :] * (I / l[:, None, :] - ddT / l3[ :, None, :])
        
        coeff = self.vol0 * self.c 
        hess = coeff[:, None, :] * (term) 
        # dedd = np.zeros((d.shape[0], d.shape[1], d.shape[1]))
        dedd = hess 
    
        Q = sp.sparse.block_diag(dedd)
        H = self.Je.T @ Q @ self.Je

        return H
        
        
class Model:
    def __init__(self, terms : List[EnergyTerm]):
        self.terms = terms
        
    
    def per_timestep_precomp(self, x, v, t):
        for term in self.terms:
            term.per_timestep_precomp(x, v, t)
    
        return
    
    def energy(self, x, v):
        return sum(term.value(x, v) for term in self.terms)

    def gradient_x(self, x, v):
        g = 0 * x
        for term in self.terms:
            gx = term.grad_x(x, v)
            if gx is not None:
                g += gx
        return g

    def gradient_v(self, x, v):
        g = 0 * x
        for term in self.terms:
            gv = term.grad_v(x, v)
            if gv is not None:
                g += gv
        return g

    # Used by integrators to build the effective Hessian
    def hess_xx(self, x, v):
        H = sp.sparse.csc_matrix((x.shape[0], x.shape[0]))
        for term in self.terms:
            H_xx = term.hess_xx(x, v)
            if H_xx is None: continue
            H = H_xx if H is None else H + H_xx
        return H

    def hess_xv(self, x, v):
        H = sp.sparse.csc_matrix((x.shape[0], v.shape[0]))
        for term in self.terms:
            H_xv = term.hess_xv(x, v)
            if H_xv is None: continue
            H = H_xv if H is None else H + H_xv
        return H
    
    def hess_vx(self, x, v):
        H = sp.sparse.csc_matrix((x.shape[0], v.shape[0]))
        for term in self.terms:
            H_vx = term.hess_vx(x, v)
            if H_vx is None: continue
            H = H_vx if H is None else H + H_vx
        return H

    def hess_vv(self, x, v):
        H = sp.sparse.csc_matrix((v.shape[0], v.shape[0]))
        for term in self.terms:
            H_vv = term.hess_vv(x, v)
            if H_vv is None: continue
            H = H_vv if H is None else H + H_vv
        return H
    
    
class BarrierFunctionType(Enum):
    CUBIC = "cubic"
    QUADRATIC = "quadratic"
    
    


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

def damping_barrier_hessian(d, d_prev):
    h = np.zeros(d.shape)
    crit = (d < 0) * (d_prev < 0)
    h[crit] =  2 
    return h.reshape(-1, 1)
    
class ContactTerm(EnergyTerm):
    
    def __init__(self, X, E, h, k, colliders, BarrierFunctionType=BarrierFunctionType.CUBIC, beta=0):
        self.X = X
        self.E = E
        self.k = k
        self.h = h
        self.dim = X.shape[1]
        self.beta = beta
        self.colliders = colliders
        
        if BarrierFunctionType == BarrierFunctionType.CUBIC:
            self.b_func = sk.energies.barrier_energies.cubic_barrier_energy
            self.db_func = sk.energies.barrier_energies.cubic_barrier_gradient
            self.d2b_func = sk.energies.barrier_energies.cubic_barrier_hessian
        # elif BarrierFunctionType == BarrierFunctionType.QUADRATIC:
        #     self.b_func = sk.energies.barrier_energies.quadratic_barrier_energy
        #     self.db_func = sk.energies.barrier_energies.quadratic_barrier_gradient
        #     self.d2b_func = sk.energies.barrier_energies.quadratic_barrier_hessian
        
        
    def get_primitive_signed_distances(self, x,return_dx=False, return_d2x=False):
        n = x.shape[0] // self.dim
        ds = []
        if return_dx:
            dxs = []
        if return_d2x:
            d2xs = []
        for i, collider in enumerate(self.colliders):
            d = collider.get_primitive_signed_distance(x)
            ds.append(d)
            
            if return_dx:
                dx = collider.get_primitive_signed_distance_gradient(x)
                dxs.append(dx)
                
            if return_d2x:
                d2x = collider.get_primitive_signed_distance_hessian(x)
                d2xs.append(d2x)
            
        if return_d2x and return_dx:
            return ds, dxs, d2xs
        elif return_d2x:
            return ds, d2xs
        if return_dx:
            return ds, dxs
        
        return ds
    
    
    
    def per_timestep_precomp(self, x, v, t):

        self.x0 = x.copy()
        self.v0 = v.copy()
        ds_prev = self.get_primitive_signed_distances(self.x0.reshape(-1, self.dim))
        self.ds_prev = ds_prev

        return
    
  
    def value(self, x, v):
        ds = self.get_primitive_signed_distances(x.reshape(-1, self.dim))
        e_density = np.zeros((x.shape[0]//self.dim, 1))
        for i, d in enumerate(ds):
            e_i =  self.k *self.b_func(d, 0)
            
            e_damping = self.beta *  damping_barrier_energy(d, self.ds_prev[i]) / self.h**2
            e_density += e_i +  e_damping
        e =  e_density.sum().item()
        return e
    
    def grad_x(self, x, v):
        ds, dxs = self.get_primitive_signed_distances(x.reshape(-1, self.dim), return_dx=True)
        g_compact = np.zeros((x.shape[0] // self.dim, self.dim))
        for i, d in enumerate(ds):
            dEdd =self.k * self.db_func(d, 0)
            
            dEdd_damping = self.beta *  damping_barrier_gradient(d, self.ds_prev[i]) / self.h**2
            g_compact += ( dEdd +  dEdd_damping) *  dxs[i]

        g =  g_compact.reshape(-1, 1)
        return g
    
    def hess_xx(self, x, v):
        ds, dxs, d2xs = self.get_primitive_signed_distances(x.reshape(-1, self.dim), 
                                                     return_dx=True,
                                                     return_d2x=True)
        
        # write it in compact form 
        H_compact = np.zeros(( x.shape[0]//self.dim, self.dim, self.dim))
        for i, d in enumerate(ds):
            d2Edd =  self.k * self.d2b_func(d, 0)[:, None, :]
            d2Edd_damp = self.beta * damping_barrier_hessian(d, self.ds_prev[i])[:, None, :] / self.h**2
            dEdd = self.k * self.db_func(d, 0)
            dEdd_damp = self.beta * damping_barrier_gradient(d, self.ds_prev[i]) / self.h**2
            
            term_1 = (d2Edd +  d2Edd_damp) * ((dxs[i][ :, :, None]@ dxs[i][ :,None, :])) 
            term_2 = (dEdd[:, None, :] + dEdd_damp[:, None, :]) * d2xs[i]
            H_compact += term_1 + term_2
        
        H_compact = sk.psd_project(H_compact)
        H = sp.sparse.block_diag(H_compact)
        H =  H
        return H
    
    
class FrictionType(Enum):
    STICKING = "sticking"
    
class FrictionTerm(EnergyTerm):
    def __init__(self, X, E, dt, k_friction,  contact_term : ContactTerm,
                 friction_type : FrictionType = FrictionType.STICKING):
        self.k_friction = k_friction
        self.friction_type = friction_type
        self.contact_term = contact_term
        self.dt = dt
        self.X = X
        self.E = E
        self.dim = X.shape[1]
        
        
    def get_active_collision_info(self, x):
        n = x.shape[0] // self.dim
        collisions = []
        ds = []
        normals = []
        tangents = []
        collider_id = []
        for i, collider in enumerate(self.contact_term.colliders):
            contacting_inds, d, normal, tangent = collider.get_active_collision_info(x.reshape(-1, self.dim))
            num_contacts = contacting_inds.shape[0]
            if num_contacts > 0:
                collisions.append(contacting_inds)
                ds.append(d)
                normals.append(normal)
                tangents.append(tangent)
                collider_id.append(i)
        return collisions, ds, normals, tangents, collider_id
    
    
    def per_timestep_precomp(self, x, v, t):
        collisions, ds, normals, tangents, collider_id = self.get_active_collision_info(x)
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
    
    def value(self, x, v):
        if self.num_collisions > 0:
            uk = (self.Tn @ v).reshape(-1, 1)
            e_friction=  0.5 * np.sum(self.k_friction * self.lambda_n * uk**2)*self.dt**2
            return e_friction
        else:
            return None
    
    def grad_v(self, x, v):
        if self.num_collisions > 0:
            uk = (self.Tn @ v).reshape(-1, 1)
            g_friction_per_contact = self.k_friction * self.lambda_n * uk *self.dt**2
            g_friction = self.Tn.T @ g_friction_per_contact 
            return g_friction
        else:
            return None

    def hess_vv(self, x, v):
        
        if self.num_collisions > 0:
            terms = np.identity(self.dim-1)
            terms = terms[None, :, :]
            hess =  self.k_friction * self.lambda_n[:, :, None] * (terms)*self.dt**2
            Q = sp.sparse.block_diag(hess)
            H_friction   = self.Tn.T @ Q @ self.Tn
            
            return H_friction
        else:
            return None
        
        
# class RayleighDampingTerm(EnergyTerm):
#     def __init__(self, X, c):
#         assert c.shape == (X.shape[0], 1), f"c should be shape {(X.shape[0], 1)}, got {c.shape}"
        
#         self.X = X
#         self.c = c
#         self.dim = X.shape[1]
        
#         H = sp.sparse.diags(c.flatten())
#         He = sp.sparse.kron(H, sp.sparse.identity(self.dim))
        
#         self.He = He

#     def value(self, x, v):
#         e = 0.5 * np.sum(self.c * v**2)
#         return e
    
#     def grad_v(self, x, v):
#         g = self.c * v.reshape(-1, self.dim)
#         g = g.reshape(-1, 1)
#         return g
    
#     def hess_vv(self, x, v):
#         H = self.He
#         return H
        
        
class RayleighDampingTerm(EnergyTerm):
    def __init__(self, M, Es, alpha, beta):
        
        self.M = M
        self.Es = Es
        self.alpha = alpha
        self.beta = beta

    def per_timestep_precomp(self, x, v, t):
        
        self.K = sp.sparse.csc_matrix((x.shape[0], x.shape[0]))
        for E in self.Es:
            K = E.hess_xx(x, v)
            if K is not None:
                self.K += K
        self.C = self.K * self.beta + self.alpha * self.M
        return
    
    def value(self, x, v):
        e = 0.5 * v.T @ self.C @ v
        return e
    
    def grad_v(self, x, v):
        g = self.C @ v
        
        return g
    
    def hess_vv(self, x, v):
        H = self.C
        return H
    
class SpinTerm(EnergyTerm):
    def __init__(self, X, E, actuation_func):
        self.X = X
        self.E = E
        self.actuation_func = actuation_func
        self.dim = X.shape[1]
  
        # EI = np.zeros((0,))
        # for primitive in self.morphology.primitives:
        #     for key in primitive.edge_labels.keys():
        #         if key == "rim_edges":
        #             rim_edges = primitive.edge_labels_world[key]
        #             EI = np.concatenate([EI, rim_edges], axis=0)
                    
        # self.EI = EI.astype(int)
        # self.E = self.morphology.f_E[self.EI]
        I =  np.repeat(np.arange(self.E.shape[0])[:, None], 2, axis=1)
        J = self.E
        V = np.ones((I.shape[0],2))/2        
        S = sp.sparse.csc_matrix((V.flatten(),
                                  (I.flatten(), J.flatten())), shape=(self.E.shape[0], X.shape[0]))
        
        self.S = S
                
        self.Se = sp.sparse.kron(self.S, sp.sparse.identity(2))
        
        self.g = np.zeros((X.shape[0]*X.shape[1], 1))
        
                
    def per_timestep_precomp(self, x, v, t):
        X = x.reshape(-1, self.dim)
        
        d = X[self.E[:, 0], :] - X[self.E[:, 1], :]
        lengths = np.linalg.norm(d, axis=1)
        tangents = d / lengths[:, None]
        
        edge_lengths = sk.edge_lengths(X, self.E).reshape(-1, 1)
        
        edge_force = tangents * edge_lengths
        
        g = self.S.T @ edge_force
        g = g.reshape(-1,1)
        a =self.actuation_func(x, v, t)
        self.g = -g * a  # linear force direction acting on each edge.
        
        # import polyscope as ps
        # ps.init()
        # mesh = ps.register_curve_network("edge_force", X, self.E)
        # # mesh.add_vector_quantity("edge_force", edge_force.reshape(-1, 2), defined_on="edges")
        # mesh.add_vector_quantity("g", g.reshape(-1, 2), defined_on="nodes")
        
        # mesh2 = ps.register_curve_network("edge_force2", X + g.reshape(-1, 2)*2e0, self.E)
        # ps.show()
        return
        
    def value(self, x, v):
        e = x.T @ self.g
        return e
    
    def grad_x(self, x, v):
        g = self.g
        return g
    
    def hess_xx(self, x, v):
        H = sp.sparse.csc_matrix((x.shape[0], x.shape[0]))
        return H
    


  
class NonLinearSpinTerm(EnergyTerm):
    def __init__(self, X, E, actuation_func):
        self.X = X
        self.E = E
        self.actuation_func = actuation_func
        self.dim = X.shape[1]
  
        # EI = np.zeros((0,))
        # for primitive in self.morphology.primitives:
        #     for key in primitive.edge_labels.keys():
        #         if key == "rim_edges":
        #             rim_edges = primitive.edge_labels_world[key]
        #             EI = np.concatenate([EI, rim_edges], axis=0)
                    
        # self.EI = EI.astype(int)
        # self.E = self.morphology.f_E[self.EI]
        I =  np.repeat(np.arange(self.E.shape[0])[:, None], 2, axis=1)
        J = self.E
        V = np.ones((I.shape[0],2))/2        
        S = sp.sparse.csc_matrix((V.flatten(),
                                  (I.flatten(), J.flatten())), shape=(self.E.shape[0], X.shape[0]))
        
        self.S = S
                
        self.Se = sp.sparse.kron(self.S, sp.sparse.identity(2))
        
        self.g = np.zeros((X.shape[0]*X.shape[1], 1))
        
        
        I = np.arange(self.E.shape[0]*2)
        J = self.E
        V = np.ones((I.shape[0]))
        
        self.v2e = sp.sparse.csc_matrix((V.flatten(), (I.flatten(), J.flatten())), shape=(self.E.shape[0]*2, X.shape[0]))
        
        
                
    def per_timestep_precomp(self, x, v, t):
        self.a = self.actuation_func(x, v, t)

        return
        
    def value(self, x, v):
        e = 0
        return e
    
    def grad_x(self, x, v):
        X = x.reshape(-1, self.dim)
        v2e = self.v2e 
        
        Xe = (v2e @ X).reshape(-1, 2, self.dim) # dimesnsions are |E|x2xdim 
        d = Xe[:, 0, :] - Xe[:, 1, :]

        edge_force = d * self.a    
        g = self.S.T @ edge_force
        g = g.reshape(-1,1) 
        return g
    
    def hess_xx(self, x, v):
        X = x.reshape(-1, self.dim)
        
        dd_dx = sk.edge_displacement_jacobian(X, self.E) * self.a
        
        
        dg_dx = self.S.T @ dd_dx
        H = sp.sparse.kron(dg_dx, sp.sparse.identity(self.dim)) 
        
        
        # def energy(x):
        #     return self.grad_x(x, v).flatten()
        # grad_fd = sk.gradient_cfd(energy, x, 1e-6)
        # d_taaest = dd_dx @ X
        # Xe = (v2e @ X).reshape(-1, 2, self.dim) # dimesnsions are |E|x2xdim 
        # d = Xe[:, 1, :] - Xe[:, 0, :]

        # edge_force = d * self.a   
        
        # g = self.S.T @ edge_force
        
        
        # #dg_dx = #dg_dd dd_dx
        # # norm_d = np.linalg.norm(d, axis=1)
        
        # # tangents = d / norm_d[:, None]
        
        # # edge_force = tangents * self.a
        
        
        
        # lengths = np.linalg.norm(d, axis=1)
        # tangents = d / lengths[:, None]
        
        # edge_lengths = sk.edge_lengths(X, self.E).reshape(-1, 1)
        # edge_force = tangents * edge_lengths
        # g = self.S.T @ edge_force
        # g = g.reshape(-1,1)
        
        
        # H = sp.sparse.csc_matrix((x.shape[0], x.shape[0]))
        return H
    


def angular_velocity(X, E, V, centroid=None):
    if centroid is None:
        centroid = X.mean(axis=0)

    # Edge geometry
    x0 = X[E[:, 0]]
    x1 = X[E[:, 1]]
    d  = x1 - x0
    lengths = np.linalg.norm(d, axis=1)

    tangents = d / lengths[:, None]

    # Edge midpoints and radii
    xm = 0.5 * (x0 + x1)
    r  = xm - centroid
    r_norm = np.linalg.norm(r, axis=1)

    # Edge velocities (midpoint)
    V = V.reshape(-1, 2)
    v_edge = 0.5 * (V[E[:, 0]] + V[E[:, 1]])

    # Tangential speed
    s = np.sum(v_edge * tangents, axis=1)

    # Least-squares angular velocity
    omega = np.sum(s * r_norm * lengths) / np.sum((r_norm ** 2) * lengths)
    return omega

class NonLinearSpinPDControlTerm(EnergyTerm):
    def __init__(self, X, E, dt, kappa_a, kappa_d,omega_target,actuation_func):
        self.X = X
        self.E = E
        self.kappa_a = kappa_a
        self.kappa_d = kappa_d
        self.omega_target = omega_target
        self.actuation_func = actuation_func
        self.dim = X.shape[1]
        self.dt = dt
  
        I =  np.repeat(np.arange(self.E.shape[0])[:, None], 2, axis=1)
        J = self.E
        V = np.ones((I.shape[0],2))/2        
        S = sp.sparse.csc_matrix((V.flatten(),
                                  (I.flatten(), J.flatten())), shape=(self.E.shape[0], X.shape[0]))
        
        self.S = S
                
        self.Se = sp.sparse.kron(self.S, sp.sparse.identity(2))
        
        self.g = np.zeros((X.shape[0]*X.shape[1], 1))
        
        
        I = np.arange(self.E.shape[0]*2)
        J = self.E
        V = np.ones((I.shape[0]))
        
        self.v2e = sp.sparse.csc_matrix((V.flatten(), (I.flatten(), J.flatten())), shape=(self.E.shape[0]*2, X.shape[0]))
        self.omega_prev = 0
            
    
    def get_angular_velocity(self, x, v):
        # X = x.reshape(-1, 2)
        
        omega = angular_velocity(x.reshape(-1, 2), self.E, v.reshape(-1, 2))
        
        return omega
    
    def per_timestep_precomp(self, x, v, t):
        self.a = self.actuation_func(x, v, t)
        
        omega = angular_velocity(x.reshape(-1, 2), self.E, v.reshape(-1, 2))
        # omega = self.get_angular_velocity(x, v)
        e = self.omega_target - omega
        dedt = -1 * (omega - self.omega_prev) / self.dt
        a = self.kappa_a * e + self.kappa_d * dedt 
        self.omega_prev = omega
        self.a = a / self.dt
        return
        
    def value(self, x, v):
        e = 0
        return e
    
    def grad_x(self, x, v):
        X = x.reshape(-1, self.dim)
        v2e = self.v2e 
        
        Xe = (v2e @ X).reshape(-1, 2, self.dim) # dimesnsions are |E|x2xdim 
        d = Xe[:, 0, :] - Xe[:, 1, :]
        dd_dx = sk.edge_displacement_jacobian(X, self.E)
        
        g = self.S.T @ (dd_dx @ X.reshape(-1, self.dim)) * self.a

        g = g.reshape(-1,1) 
        return g
    
    def hess_xx(self, x, v):
        X = x.reshape(-1, self.dim)
        
        dd_dx = sk.edge_displacement_jacobian(X, self.E) * self.a
        
        dg_dx = self.S.T @ dd_dx
        H = sp.sparse.kron(dg_dx, sp.sparse.identity(self.dim)) 
        return H
    




