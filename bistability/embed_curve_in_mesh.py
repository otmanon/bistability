import numpy as np
import igl

def embed_curve_in_mesh(V, F, curve_pos, curve_edge, bI):
    '''
    Given a curve defined by a set of vertices and edges,
    and a triangle mesh,
    as well as a set of indices of the triangles that contain the curve, this function
    embeds the curve in the mesh by adding new vertices where the curve interestcet the edges of the triangles of the mesh.
    '''
    Fc = F[bI]
    n_triangles = len(bI)
    
    curve_edge = curve_edge.astype(int)
    # Get the two intersection points for each triangle
    # curve_pos has 2 points per triangle, ordered consecutively
    v3 = curve_pos[curve_edge[:, 0]]  # First intersection point for each triangle
    v4 = curve_pos[curve_edge[:, 1]]  # Second intersection point for each triangle
    
    # Get triangle vertices
    v0 = V[Fc[:, 0]]
    v1 = V[Fc[:, 1]]
    v2 = V[Fc[:, 2]]
    
    # Compute distances from intersection points to triangle edges to determine which edges are intersected
    # Edge 0: (v1, v2) - opposite to v0
    # Edge 1: (v2, v0) - opposite to v1
    # Edge 2: (v0, v1) - opposite to v2
    
    # Distance from point to line segment
    def dist_to_edge(p, e0, e1):
        # Vector along edge
        edge_vec = e1 - e0
        # Vector from edge start to point
        to_point = p - e0
        # Projection parameter
        t = np.clip(np.sum(to_point * edge_vec, axis=1, keepdims=True) / (np.sum(edge_vec * edge_vec, axis=1, keepdims=True) + 1e-10), 0, 1)
        # Closest point on edge
        closest = e0 + t * edge_vec
        # Distance
        return np.linalg.norm(p - closest, axis=1)
    

    # Check which edges are closest to intersection points
    dist_v3_to_e0 = dist_to_edge(v3, V[Fc[:, 1]], V[Fc[:, 2]])  # Edge opposite v0
    dist_v3_to_e1 = dist_to_edge(v3, V[Fc[:, 2]], V[Fc[:, 0]])  # Edge opposite v1
    dist_v3_to_e2 = dist_to_edge(v3, V[Fc[:, 0]], V[Fc[:, 1]])  # Edge opposite v2
    
    dist_v4_to_e0 = dist_to_edge(v4, V[Fc[:, 1]], V[Fc[:, 2]])
    dist_v4_to_e1 = dist_to_edge(v4, V[Fc[:, 2]], V[Fc[:, 0]])
    dist_v4_to_e2 = dist_to_edge(v4, V[Fc[:, 0]], V[Fc[:, 1]])
    
    # Find which edges are intersected (minimum distance)
    dists_v3 = np.stack([dist_v3_to_e0, dist_v3_to_e1, dist_v3_to_e2], axis=1)
    dists_v4 = np.stack([dist_v4_to_e0, dist_v4_to_e1, dist_v4_to_e2], axis=1)
    v3_edge = np.argmin(dists_v3, axis=1)
    v4_edge = np.argmin(dists_v4, axis=1)
    
    # Determine the non-intersected edge (the one that's neither v3_edge nor v4_edge)
    # For each triangle, find the edge index that is not v3_edge or v4_edge
    all_edges = np.array([0, 1, 2])
    # Create a mask for each edge to check if it's the non-intersected one
    edge_mask_v3 = np.zeros((n_triangles, 3), dtype=bool)
    edge_mask_v3[np.arange(n_triangles), v3_edge] = True
    edge_mask_v4 = np.zeros((n_triangles, 3), dtype=bool)
    edge_mask_v4[np.arange(n_triangles), v4_edge] = True
    v3_edge_mask_ind = np.argmax(edge_mask_v3.astype(int), axis=1)
    v4_edge_mask_ind = np.argmax(edge_mask_v4.astype(int), axis=1)
    non_intersected_edge = np.argmin(edge_mask_v3.astype(int) + edge_mask_v4.astype(int), axis=1)
    
    edge_0_mask = non_intersected_edge == 0
    edge_1_mask = non_intersected_edge == 1
    edge_2_mask = non_intersected_edge == 2

    
    n_orig_verts = V.shape[0]
    # Add new vertices to V of edge_0_mask 
    V_new = np.concatenate([V, v3[edge_0_mask], v4[edge_0_mask]], axis=0)
    n_edge_0 = v3[edge_0_mask].shape[0]
    # Create vertex indices for new vertices
    v3_idx = n_orig_verts + np.arange(n_edge_0)
    v4_idx = n_orig_verts + n_edge_0 + np.arange(n_edge_0)
    F_new_1_edge_0 = np.stack([v4_idx, v3_idx, Fc[edge_0_mask, 1]], axis=1)
    F_new_2_edge_0 = np.stack([Fc[edge_0_mask, 0], v3_idx, v4_idx ], axis=1)
    F_new_3_edge_0 = np.stack([ Fc[edge_0_mask, 1],Fc[edge_0_mask, 2], v4_idx], axis=1)

    
    
    n_orig_verts = V_new.shape[0]
    V_new = np.concatenate([V_new, v3[edge_1_mask], v4[edge_1_mask]], axis=0)
    n_edge_1 = v3[edge_1_mask].shape[0]
    v3_idx = n_orig_verts + np.arange(n_edge_1)
    v4_idx = n_orig_verts + n_edge_1 + np.arange(n_edge_1)

    F_new_1_edge_1 = np.stack([Fc[edge_1_mask, 0],v4_idx, Fc[edge_1_mask, 2]], axis=1)
    F_new_2_edge_1 = np.stack([Fc[edge_1_mask, 0], v3_idx, v4_idx ], axis=1)
    F_new_3_edge_1 = np.stack([  v4_idx, v3_idx, Fc[edge_1_mask, 1]], axis=1)

    
    
    n_orig_verts = V_new.shape[0]
    V_new = np.concatenate([V_new, v3[edge_2_mask], v4[edge_2_mask]], axis=0)
    n_edge_2 = v3[edge_2_mask].shape[0]
    v3_idx = n_orig_verts + np.arange(n_edge_2)
    v4_idx = n_orig_verts + n_edge_2 + np.arange(n_edge_2)

    F_new_1_edge_2 = np.stack([Fc[edge_2_mask, 0], Fc[edge_2_mask, 1], v4_idx], axis=1)
    F_new_2_edge_2 = np.stack([Fc[edge_2_mask, 0],  v4_idx, v3_idx ], axis=1)
    F_new_3_edge_2 = np.stack([v3_idx, v4_idx, Fc[edge_2_mask, 2]], axis=1)
    
    
    
    # Create the 4 new faces for each triangle
    # Triangles: [v0, v3, v5], [v2, v5, v4], [v3, v4, v5], [v4, v3, v1]

    # Combine all new faces
    F_new_triangles = np.concatenate([F_new_1_edge_0, F_new_2_edge_0, F_new_3_edge_0,
                                      F_new_1_edge_1, F_new_2_edge_1, F_new_3_edge_1, 
                                      F_new_1_edge_2, F_new_2_edge_2, F_new_3_edge_2], axis=0)
    
    # import polyscope as ps
    # Remove original triangles and add new ones
    F_remaining = np.delete(F, bI, axis=0)
    F2 = np.concatenate([F_remaining, F_new_triangles], axis=0)

    # Remove duplicate vertices and faces using igl
    V2, IJ, JI = igl.remove_duplicate_vertices(V_new, 1e-4)
    F3 = JI[F2]

    return V2, F3
