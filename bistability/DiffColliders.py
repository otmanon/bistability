import numpy as np
# =============================================================================
# COLLIDERS - Stateless, receive flat params dict
# =============================================================================

class DiffCollider():
    """Base class for differentiable colliders"""
    SUPPORTED_PARAMS = []
    
    def get_primitive_signed_distance(self, x, params):
        """
        Args:
            x: (n_vertices, dim) positions
            params: flat dict like {'p': array, 'n': array}
        """
        raise NotImplementedError
    
    def get_primitive_signed_distance_gradient(self, x, params):
        """∂d/∂x"""
        raise NotImplementedError
    
    def get_primitive_signed_distance_hessian(self, x, params):
        """∂²d/∂x²"""
        raise NotImplementedError
    
    def get_primitive_signed_distance_gradient_wrt_params(self, x, params):
        """Returns dict: {param_name: gradient_array}"""
        raise NotImplementedError
    
    def get_primitive_signed_distance_hessian_wrt_x_and_params(self, x, params):
        """Returns dict: {param_name: hessian_array}"""
        raise NotImplementedError


class DiffPlaneCollider(DiffCollider):
    SUPPORTED_PARAMS = ['p', 'n']
    
    def __init__(self):
        self.dim = 2
    
    def get_primitive_signed_distance(self, x, params):
        """params = {'p': array, 'n': array}"""
        p = params['p']
        n = params['n']
        x2p = x - p.reshape(-1, self.dim)
        return x2p @ n
    
    def get_primitive_signed_distance_gradient(self, x, params):
        n = params['n']
        return np.repeat(n.reshape(-1, self.dim), x.shape[0], axis=0)
    
    def get_primitive_signed_distance_hessian(self, x, params):
        return np.zeros((x.shape[0], self.dim, self.dim))
    
    def get_primitive_signed_distance_gradient_wrt_params(self, x, params):
        p = params['p']
        n = params['n']
        return {
            'p': -np.repeat(n.reshape(1, -1), x.shape[0], axis=0),
            'n': x - p.reshape(-1, self.dim)
        }
    
    def get_primitive_signed_distance_hessian_wrt_x_and_params(self, x, params):
        n_vertices = x.shape[0]
        dim = self.dim
        
        # ∂²d/∂x∂p = 0
        d2d_dxdp = np.zeros((n_vertices, dim, dim))
        
        # ∂²d/∂x∂n = I
        d2d_dxdn = np.zeros((n_vertices, dim, dim))
        for i in range(n_vertices):
            d2d_dxdn[i] = np.eye(dim)
        
        return {'p': d2d_dxdp, 'n': d2d_dxdn}
    
    def geometry(self, params, width=100):
        p = params['p']
        n = params['n']
        tangent = np.array([-n[1], n[0]])
        V_ground = np.array([p - tangent * width, p + tangent * width])
        E_ground = np.array([[0, 1]])
        return V_ground, E_ground
    
    def get_active_collision_info(self, X, params):
        sdf = self.get_primitive_signed_distance(X, params)
        n = params['n']
        
        contacting_inds = np.where(sdf < 0)[0]
        num_contacts = len(contacting_inds)
        
        sdf_active = sdf[contacting_inds] if num_contacts > 0 else np.array([])
        normals = np.tile(n, (num_contacts, 1)) if num_contacts > 0 else np.zeros((0, 2))
        tangents = np.tile([-n[1], n[0]], (num_contacts, 1)) if num_contacts > 0 else np.zeros((0, 2))
        
        return contacting_inds, sdf_active, normals, tangents


class DiffSphereCollider(DiffCollider):
    SUPPORTED_PARAMS = ['center', 'radius']
    
    def get_primitive_signed_distance(self, x, params):
        """params = {'center': array, 'radius': scalar}"""
        center = params['center']
        radius = params['radius']
        disp = x - center.reshape(-1, 2)
        dist = np.linalg.norm(disp, axis=1)
        return dist - radius
    
    def get_primitive_signed_distance_gradient(self, x, params):
        center = params['center']
        disp = x - center.reshape(-1, 2)
        dist = np.linalg.norm(disp, axis=1, keepdims=True)
        dist_safe = np.maximum(dist, 1e-12)
        return disp / dist_safe
    
    def get_primitive_signed_distance_hessian(self, x, params):
        center = params['center']
        disp = x - center.reshape(-1, 2)
        dist = np.linalg.norm(disp, axis=1, keepdims=True)
        dist_safe = np.maximum(dist, 1e-12)
        u = disp / dist_safe
        
        n_vertices = x.shape[0]
        hess = np.zeros((n_vertices, 2, 2))
        for i in range(n_vertices):
            hess[i] = (np.eye(2) - np.outer(u[i], u[i])) / dist_safe[i, 0]
        return hess
    
    def get_primitive_signed_distance_gradient_wrt_params(self, x, params):
        center = params['center']
        disp = x - center.reshape(-1, 2)
        dist = np.linalg.norm(disp, axis=1, keepdims=True)
        dist_safe = np.maximum(dist, 1e-12)
        
        return {
            'center': -disp / dist_safe,
            'radius': -np.ones((x.shape[0], 1))
        }
    
    def get_primitive_signed_distance_hessian_wrt_x_and_params(self, x, params):
        center = params['center']
        disp = x - center.reshape(-1, 2)
        dist = np.linalg.norm(disp, axis=1, keepdims=True)
        dist_safe = np.maximum(dist, 1e-12)
        n_vec = disp / dist_safe
        
        n_vertices = x.shape[0]
        d2d_dxdcenter = np.zeros((n_vertices, 2, 2))
        for i in range(n_vertices):
            I_minus_nnT = np.eye(2) - np.outer(n_vec[i], n_vec[i])
            d2d_dxdcenter[i] = -I_minus_nnT / dist_safe[i, 0]
        
        return {
            'center': d2d_dxdcenter,
            'radius': np.zeros((n_vertices, 2, 1))
        }
    
    def geometry(self, params, res=100):
        center = params['center']
        radius = params['radius']
        V, E = sk.circle_outline(radius=radius, n=res)
        return V + center, E
    
    def get_active_collision_info(self, X, params):
        center = params['center']
        sdf = self.get_primitive_signed_distance(X, params)
        
        contacting_inds = np.where(sdf < 0)[0]
        num_contacts = len(contacting_inds)
        
        normals = np.zeros((num_contacts, 2))
        tangents = np.zeros((num_contacts, 2))
        sdf_active = sdf[contacting_inds] if num_contacts > 0 else np.array([])
        
        if num_contacts > 0:
            normals = X[contacting_inds] - center
            normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
            tangents[:, 0] = -normals[:, 1]
            tangents[:, 1] = normals[:, 0]
        
        return contacting_inds, sdf_active, normals, tangents

