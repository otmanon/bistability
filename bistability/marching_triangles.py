import numpy as np

def marching_triangles(V, F, field):
    '''
    Given a field defined on the vertices of a mesh, 
    this function finds the zero-level set curve on the triangle mesh using 
    marching triangles.
    '''
    
    sign = np.sign(field[F])

    same_sign = (sign[:, 0] == sign[:, 1]) * (sign[:, 0] ==sign[:, 2])

    same_sign = same_sign + (sign[:, 0]==0) + (sign[:, 1]==0) + (sign[:, 2]==0)
    sign_change = ~same_sign
    
    bI = np.where(sign_change)[0]
    
    signs = sign[sign_change]
    
    case_1 = (signs[:, 0] == signs[:, 1] ) * ~(signs[:, 0] == signs[:, 2])
    case_1_mid_0  = (V[F[bI[case_1], 0]] + V[F[bI[case_1], 2]])/2
    case_1_mid_1  = (V[F[bI[case_1], 1]] + V[F[bI[case_1], 2]])/2
    # then place en edge from vert 0 to vert 2 and vert 1 to vert 2
    
    phi0 = np.abs(field[F[bI[case_1], 0]]).reshape(-1, 1)
    phi1 = np.abs(field[F[bI[case_1], 1]]).reshape(-1, 1)
    phi2 = np.abs(field[F[bI[case_1], 2]]).reshape(-1, 1)
    total_0 = np.abs(phi0 + phi2).reshape(-1, 1)
    total_1 = np.abs(phi1 + phi2).reshape(-1, 1)
    
    case_1_mid_0 = (phi2 * V[F[bI[case_1], 0]] + phi0 * V[F[bI[case_1], 2]]) / total_0
    case_1_mid_1 = (phi2 * V[F[bI[case_1], 1]] + phi1 * V[F[bI[case_1], 2]]) / total_1
    
    case_2 = (signs[:, 0] == signs[:, 2] ) * ~(signs[:, 0] == signs[:, 1])
    # case_2_mid_0  = (V[F[bI[case_2], 2]] + V[F[bI[case_2], 1]])/2
    # case_2_mid_1  = (V[F[bI[case_2], 0]] + V[F[bI[case_2], 1]])/2
    phi0 = np.abs(field[F[bI[case_2], 0]]).reshape(-1, 1)
    phi1 = np.abs(field[F[bI[case_2], 1]]).reshape(-1, 1)
    phi2 = np.abs(field[F[bI[case_2], 2]]).reshape(-1, 1)
    total_0 = np.abs(phi0 + phi1).reshape(-1, 1)
    total_1 = np.abs(phi2 + phi1).reshape(-1, 1)
    case_2_mid_0 = (phi1 * V[F[bI[case_2], 0]] + phi0 * V[F[bI[case_2], 1]]) / total_0
    # Edge 2-1
    case_2_mid_1 = (phi1 * V[F[bI[case_2], 2]] + phi2 * V[F[bI[case_2], 1]]) / total_1

    case_3 = (signs[:, 1] == signs[:, 2] ) * ~(signs[:, 1] == signs[:, 0])
    # case_3_mid_0  = (V[F[bI[case_3], 1]] + V[F[bI[case_3], 0]])/2
    # case_3_mid_1  = (V[F[bI[case_3], 2]] + V[F[bI[case_3], 0]])/2
    phi0 = np.abs(field[F[bI[case_3], 0]]).reshape(-1, 1)
    phi1 = np.abs(field[F[bI[case_3], 1]]).reshape(-1, 1)
    phi2 = np.abs(field[F[bI[case_3], 2]]).reshape(-1, 1)
    total_0 = np.abs(phi0 + phi1).reshape(-1, 1)
    total_1 = np.abs(phi2 + phi0).reshape(-1, 1)
    case_3_mid_0 = (phi0 * V[F[bI[case_3], 1]] + phi1 * V[F[bI[case_3], 0]])/total_0
    case_3_mid_1 = (phi0 * V[F[bI[case_3], 2]] + phi2 * V[F[bI[case_3], 0]])/total_1

    mid_case_1 = np.concatenate((case_1_mid_0, case_1_mid_1), axis=1).flatten().reshape(-1, 3)
    mid_case_2 = np.concatenate((case_2_mid_0, case_2_mid_1), axis=1).flatten().reshape(-1, 3)
    mid_case_3 = np.concatenate((case_3_mid_0, case_3_mid_1), axis=1).flatten().reshape(-1, 3)
    mids = np.concatenate((mid_case_1, mid_case_2, mid_case_3), axis=0)

    curve_pos = mids
    curve_edge = np.concatenate((np.arange(0, curve_pos.shape[0]/2).reshape(-1, 1)*2, np.arange(0, curve_pos.shape[0]/2).reshape(-1, 1)*2+1),
                                axis=1)

    return curve_pos, curve_edge, bI
