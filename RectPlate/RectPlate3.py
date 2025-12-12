from fenics import *
import numpy as np
#from matplotlib import pyplot as plt

# Parameters
save_pvd = True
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

lx = 1.5
ly = 1.0
th = 0.05

nu21 = nu12 * E2 / E1
D11 = E1*th**3 / (12 * (1 - nu12 * nu21))
D12 = nu21 * D11
D22 = E2 / E1 * D11
D66 = G12 * th**3 / 12
Dhat12 = 2*(D12 + 2*D66)
I0 = rho * th



# Mesh
print("Mesh")
mesh = RectangleMesh(
    p0=Point(-0.5*lx, -0.5*ly), p1=Point(0.5*lx, 0.5*ly), nx=100, ny=100)
V = FunctionSpace(mesh, 'CG', 2)

# Dirichlet condition
def boundary(x, on_boundary):
    #return near(x[0], -0.5*lx) or near(x[0], 0.5*lx) or near(x[1], -0.5*ly) or near(x[1], 0.5*ly)
    return on_boundary

# Differential operator
def diff_op(u):
    return as_vector([D11 * u.dx(0).dx(0), D22 * u.dx(1).dx(1), 2 * Dhat12 * u.dx(0).dx(1)])

print("BC")
bc = DirichletBC(V, Constant(0), boundary)

print("VF")
u = TrialFunction(V)
v = TestFunction(V)
n = FacetNormal(mesh)
h = CellDiameter(mesh)
h_avg = (h('+') + h('-'))/2.0

# Penalty parameter
alpha = Constant(4.0)

b = I0 * u * v * dx
a = dot(diff_op(u), diff_op(v)) * dx \
  - inner(avg(div(grad(u))), jump(grad(v), n))*dS \
  - inner(jump(grad(u), n), avg(div(grad(v))))*dS \
  + alpha/h_avg*inner(jump(grad(u),n), jump(grad(v),n))*dS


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
solver = SLEPcEigenSolver(A, B)
solver.parameters['problem_type'] = 'pos_gen_non_hermitian'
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
    # if freq > 1:
    #     u = Function(V)
    #     u.vector()[:] = eigvec
    #     if save_pvd:
    #         vtkfile = File(f'results/rect_plate3/eigenvec_{i}.pvd')
    #         vtkfile << u
    #     eigvecs.append(eigvec)
    #     freqs.append(freq)
Wth = []
for n in range(1, 10):
    for m in range(1, 10):
        wth2 = np.pi**4 / (rho * th * ly**4) * (D11 * m**4 * (ly/lx)**4 + 2*(D12 + 2*D66)*(m*n)**2 *(ly / lx)**2 + D22*n**4)
        Wth.append(sqrt(wth2))

Wth = np.array(Wth)
# Fth = np.array([36.0, 74.296, 74.297, 108.592])

# Fth = Fth / (lx**2 * sqrt(rho * th / D22) * (2*np.pi))
Fth = Wth / (2*pi)
Fth = np.sort(Fth)
print(Fth)


