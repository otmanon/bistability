

import numpy as np
import simkit as sk
import torch 

import bistability as bi

N = 10
x = np.arange(N).reshape(-1, 1)
y = np.zeros((N, 1))
X = np.concatenate([x, y], axis=1)
Ei = np.arange(N-1).reshape(-1, 1)
E = np.concatenate([Ei, Ei+1], axis=1)

Hi = np.arange(N-2).reshape(-1, 1)
H = np.concatenate([Hi, Hi+1, Hi+2], axis=1)

pinI = np.array([0, N-1])
movI = np.array([N-1])


ym_joints = np.ones((H.shape[0], 1)) * 1.0e2
theta0_joints = sk.hinge_angles(X, H).reshape(-1, 1)
th_joints = np.ones((H.shape[0], 1)) * 1.0 
w_joints = np.ones((H.shape[0], 1)) * 1.0

ym_edges = np.ones((E.shape[0], 1)) * 1.0e2
th_edges = np.ones((E.shape[0], 1)) * 1.0
l0_edges = sk.edge_lengths(X, E).reshape(-1, 1)
w_edges = np.ones((E.shape[0], 1)) * 1.0
# build modesl
bt = bi.DiffBendingTerm(X, H, ym_joints, theta0_joints, w_joints, th_joints)
ms = bi.DiffMassSpringTerm(X, E, ym_edges, l0_edges, th_edges)
pi = bi.DiffQuadraticSoftPenaltyTerm(
    pinI, X[pinI], N, 1e8
)
gravity = bi.DiffGravityTerm(X, E, 1.0, -1)

model = bi.DiffModel({
    'bending': bt,
    'mass_spring': ms,
    'pinning': pi,
    'gravity': gravity
})

params = {
    'bending': {},
    'mass_spring': {},
    'pinning': {},
    'gravity': {},
}


# built time integrator
integrator = bi.DiffStatic()

# solve 
solver = bi.DiffNewtonSolver(max_iter=100, tol=1e-6)


# initial state
state = bi.StaticState()
state.x = X.reshape(-1, 1)
v = np.zeros((2*N, 1))

# solve
# x, v = solver.solve(x0, v0, integrator, model, params)

import polyscope as ps

x0I = X[movI]
ps.init()
mesh = ps.register_curve_network("mesh", X, E)
x = state.x.copy()
for i in range(10):
    # x0I[0, 0] = x0I[0, 0] - 0.1
    x_next = solver.solve(x, integrator, state, model, params)
    x = x_next.copy()
    
    state.x = x.copy()
    
    mesh.update_node_positions(x.reshape(-1, 2))
    
    print(x)
    ps.frame_tick()
    
ps.show()
    
