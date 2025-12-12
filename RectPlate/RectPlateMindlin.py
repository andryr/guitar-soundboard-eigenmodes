from fenics import *
import numpy as np
from matplotlib import pyplot as plt

# Parameters
save_pvd = False
lx = 1.0
ly = 1.0
h = 0.001
E = 205e9
nu = 0.25
rho = 2400

lambda_ = (nu*E)/((1+nu)*(1-2*nu))
mu = E/(2*(1+nu))
D = E*h**3 / (12*(1 - nu**2))

# Mesh
print("Mesh")
mesh = RectangleMesh(
    p0=Point(-0.5*lx, -0.5*ly), p1=Point(0.5*lx, 0.5*ly), nx=100, ny=100)
V = VectorFunctionSpace(mesh, 'P', 2, dim=3)

# Dirichlet condition
class Clamped(SubDomain):
    def inside(self, x, on_boundary):
        return on_boundary and (near(x[0], -0.5*lx) or near(x[0], 0.5*lx) or near(x[1], -0.5*ly) or near(x[1], 0.5*ly))

clamped_bdr = Clamped()
bc = DirichletBC(V, Constant((0, 0, 0)), clamped_bdr)

# Stiffness tensor
C11 = lambda_ * np.ones((3, 3)) + 2*mu*np.identity(3)
C22 = mu*np.identity(3)

C = np.block([[C11, np.zeros((3, 3))],
            [np.zeros((3, 3)), C22]])
C = as_matrix(C)

Cm11 = np.array([[C[0, 0] - C[0, 2]**2/C[2, 2], C[0, 1] - C[0,2]*C[1,2]/C[2,2]],
        [0, C[1, 1] - C[1, 2]**2/C[2,2]]])
Cm = np.block([[Cm11, np.zeros((2, 3))],
                [np.zeros((3, 2)), C22]])
# shear_factor = 5/(6*(1-nu))
shear_factor = 5.0 / 6.0
Cm[2,2] *= shear_factor
Cm[3,3] *= shear_factor
Cm = as_matrix(Cm)
print(Cm)

print("VF")
u = TrialFunction(V)
v = TestFunction(V)
n = FacetNormal(mesh)
grad_u = grad(u)

eps = h / 2.0 # half thickness

a = eps**3 / 3 * (Cm[0,0] * u[0].dx(0) * v[0].dx(0) +Cm[0,1] *(u[0].dx(0) * v[1].dx(1) + u[1].dx(1) * v[0].dx(0))
+ Cm[1, 1]*u[1].dx(1)*v[1].dx(1) + Cm[4,4] * (u[0].dx(1) + u[1].dx(0)) *(v[0].dx(1) + v[1].dx(0))) * dx \
    + eps * (C[2,2] * (u[2].dx(1) - u[1]) * (v[2].dx(1) - v[1]) + C[3,3] * (u[2].dx(0) - u[0])*(v[2].dx(0) - v[0])) * dx
b = rho * eps**3/3 * (u[0]*v[0] + u[1]*v[1]) * dx + rho * eps * (u[2]*v[2]) * dx

# Eigenvalue problem
A = PETScMatrix()
B = PETScMatrix()
# assemble(a, tensor=A)
# bc.apply(A)
# assemble(b, tensor=B)
# bc.apply(B)

print("Assembling matrices")
dummy = v[0]*dx
A = PETScMatrix()
assemble_system(a, dummy, bc, A_tensor=A)
B = PETScMatrix()
assemble_system(b, dummy, bc, A_tensor=B)

print ('Is symmetric?', A.mat().isSymmetric(1e-10))

print("Solving eigenvalue problem")
solver = SLEPcEigenSolver(A, B)
solver.parameters['problem_type'] = 'gen_non_hermitian'
solver.parameters['spectral_transform'] = 'shift-and-invert'
solver.parameters['spectral_shift'] = 20.0
solver.solve(100)
k = solver.get_number_converged()
print(f'{k} eigenvalues converged')
eigvecs = [] # list of eigenvectors
freqs = [] # list of eigenvalues
Q = FunctionSpace(mesh, "DG", 0) # Space for derivative

for i in range(k):
    eigval, _, eigvec, _ = solver.get_eigenpair(i)
    freq = sqrt(eigval) / (2*pi)
    # print(f"Eigen value : {eigval}, freq : {freq}")
    if freq > 1:
        freqs.append(freq)
    # u = Function(V)
    # u.vector()[:] = eigvec
    # if freq > 1:
    #     if save_pvd:
    #         vtkfile = File(f'results/eigenvec_{i}.pvd')
    #         vtkfile << u
    #     eigvecs.append(eigvec)
    #     freqs.append(freq)
    #     udx = project(u[0].dx(0), Q)
    #     vtkfile = File('test.pvd')
    #     vtkfile << udx
print(freqs)
Fth = np.array([36.0, 74.296, 74.297, 108.592])
# Fth = np.array([60.856, 94.273, 151.419, 180.997])
Fth = Fth /(lx**2 *  sqrt(rho * h / D)) / (2*np.pi)

print(Fth)


