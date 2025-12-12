from fenics import *
import numpy as np
#from matplotlib import pyplot as plt

# Parameters
save_pvd = False
E1      = 11.6e9
E2      = 0.9e9
E3      = 0.5e9
G12     = 0.75e9
G13     = 0.72e9
G23     = 0.039e9
nu12    = 0.37
nu13    = 0.47
nu23    = 0.43
rho    = 390

lx = 1.0
ly = 1.0
h = 0.05

nu21 = nu12 * E2 / E1
D11 = E1*h**3 / (12 * (1 - nu12 * nu21))
D12 = nu21 * D11
D22 = E2 / E1 * D11
D66 = G12 * h**3 / 12
Dhat12 = 2*(D12 + 2*D66)
I0 = rho * h

# Mesh
print("Mesh")
mesh = RectangleMesh(
    p0=Point(-0.5*lx, -0.5*ly), p1=Point(0.5*lx, 0.5*ly), nx=40, ny=40)
V = FunctionSpace(mesh, 'Lagrange', 2)

# Dirichlet condition
def boundary(x, on_boundary):
    return near(x[0], -0.5*lx) or near(x[0], 0.5*lx) or near(x[1], -0.5*ly) or near(x[1], 0.5*ly)

print("BC")
bc = DirichletBC(V, Constant(0), boundary)

print("VF")
u = TrialFunction(V)
v = TestFunction(V)
n = FacetNormal(mesh)

b = I0 * u * v * dx

a = (D11 * (u.dx(0).dx(0) * v.dx(0).dx(0))) * dx #+ u.dx(0).dx(0).dx(0) * v * n[1] * ds)
a += (D22 * (u.dx(1).dx(1) * v.dx(1).dx(1))) * dx #+ u.dx(1).dx(1).dx(1) * v * n[0] * ds)
a += (2 * Dhat12 * (u.dx(0).dx(1) * v.dx(0).dx(1))) * dx #+ u.dx(0).dx(1).dx(1) * v * n[0] * ds)

# Eigenvalue problem
# A = PETScMatrix()
# B = PETScMatrix()
# assemble(a, tensor=A)
# bc.apply(A)
# assemble(b, tensor=B)
#bc.apply(B)

print("Assembling matrices")
dummy = v*dx
A = PETScMatrix()
assemble_system(a, dummy, bc, A_tensor=A)
B = PETScMatrix()
assemble_system(b, dummy, bc, A_tensor=B)

# print(A.array(), B.mat())

print ('Is symmetric?', A.mat().isSymmetric(1e-10))

print("Solving eigenvalue problem")
solver = SLEPcEigenSolver(A)
# solver.parameters['problem_type'] = 'gen_non_hermitian'
solver.parameters['spectral_transform'] = 'shift-and-invert'
solver.parameters['spectral_shift'] = 1e-10
solver.solve(20)
k = solver.get_number_converged()
print(f'{k} eigenvalues converged')
eigvecs = [] # list of eigenvectors
freqs = [] # list of eigenvalues
for i in range(k):
    eigval, _, eigvec, _ = solver.get_eigenpair(i)
    # eigval = 1.0 / eigval
    freq = sqrt(eigval) / (2*pi)
    print(f"Eigen value : {eigval}, freq : {freq}")
    u = Function(V)
    u.vector()[:] = eigvec
    if freq > 1:
        if save_pvd:
            vtkfile = File(f'results/eigenvec_{i}.pvd')
            vtkfile << u
        eigvecs.append(eigvec)
        freqs.append(freq)

Fth = np.array([36.0, 74.296, 74.297, 108.592])

Fth = Fth / (lx**2 * sqrt(rho * h / D22) * (2*np.pi))

print(Fth)


