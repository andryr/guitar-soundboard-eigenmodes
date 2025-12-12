from fenics import *
import numpy as np
from matplotlib import pyplot as plt
import time

# Parametres Epicea (page 190/320)
E1      = 11.6e9
E2      = 0.9e9
E3      = 0.5e9
G12     = 0.75e9
G13     = 0.72e9
G23     = 0.039e9
Nu12    = 0.37
Nu13    = 0.47
Nu23    = 0.43
erho    = 390

# Parametres Hetre (page 190/320)
hE1      = 13.7e9
hE2      = 2.24e9
hE3      = 1.114e9
hG12     = 1.61e9
hG13     = 1.06e9
hG23     = 0.46e9
hNu12    = 0.3
hNu13    = 0.3
hNu23    = 0.3
hrho     = 750

h = 0.0070

c        = 340 # vitesse du son dans l air

degree = 3


start = time.time()

# Mesh
print("Mesh")
mesh = Mesh()
with XDMFFile("guitare.xdmf") as infile:
    infile.read(mesh)
print(f'max diam={mesh.hmax()}')

V = VectorFunctionSpace(mesh, 'P', degree, dim=3)

# Dirichlet condition
class Clamped(SubDomain):
    def inside(self, x, on_boundary):
        if on_boundary:
            print(x)
        return on_boundary and (0 <= x[2] <= h) and near(x[0])

class Free(SubDomain):
    def inside(self, x, on_boundary):
        return on_boundary and (x[2] <= 0 or x[2] >= h)
 
print("BC")
clamped_bdr = Clamped()
free_bdr = Free()
boundary_parts = MeshFunction('size_t', mesh, mesh.topology().dim()-1)
boundary_parts.set_all(0)
free_bdr.mark(boundary_parts, 1)

bc = DirichletBC(V, Constant((0, 0, 0)), boundary_parts, 0)

# Stiffness tensor
def C_orth(E1, E2, E3, Nu12, Nu13, Nu23, G12, G13, G23):
    S11 = np.array([[1/E1, -Nu12/E1, -Nu13/E1], [-Nu12/E1, 1/E2, -Nu23/E2], [-Nu13/E1, -Nu23/E2, 1/E3]])
    C11 = np.linalg.inv(S11)
    C22 = np.array([[2*G23, 0, 0], [0, 2*G13, 0],  [0, 0, 2*G12]])
    C = np.block([[C11, np.zeros((3, 3))],
                [np.zeros((3, 3)), C22]])
    return as_matrix(C)


def epsilon(u):
    grad_u = grad(u)
    return as_vector([grad_u[0, 0], grad_u[1, 1], grad_u[2, 2], grad_u[1, 2] + grad_u[2, 1], grad_u[0, 2] + grad_u[2, 0], grad_u[0, 1] + grad_u[1, 0]])


print("VF")
u = TrialFunction(V)
v = TestFunction(V)

z = Expression('x[2]', degree=degree)
C_epicea = C_orth(E1, E2, E3, Nu12, Nu13, Nu23, G12, G13, G23)
C_hetre = C_orth(hE1, hE2, hE3, hNu12, hNu13, hNu23, hG12, hG13, hG23)
C = conditional(le(z, h), C_epicea, C_hetre)
rho = conditional(le(z, h), erho, hrho)

a = dot(C * epsilon(u), epsilon(v))*dx
b = rho * dot(u, v)*dx

# Eigenvalue problem
A = PETScMatrix()
B = PETScMatrix()

print("Assembling matrices")
dummy = v[0]*dx
A = PETScMatrix()
assemble_system(a, dummy, bc, A_tensor=A)
B = PETScMatrix()
assemble_system(b, dummy, bc, A_tensor=B)

print ('Is symmetric?', A.mat().isSymmetric(1e-5))

print("Solving eigenvalue problem")
solver = SLEPcEigenSolver(A, B)
solver.parameters['problem_type'] = 'gen_hermitian'
solver.parameters['spectral_transform'] = 'shift-and-invert'
solver.parameters['spectral_shift'] = 20.0
solver.solve(40)
k = solver.get_number_converged()
print(f'{k} eigenvalues converged')
eigvecs = [] # list of eigenvectors
freqs = [] # list of eigenfreqs
for i in range(k):
    eigval, _, eigvec, _ = solver.get_eigenpair(i)
    freq = sqrt(eigval) / (2*pi)
    print(f"Eigen value : {eigval}, freq : {freq}")
    if freq > 1:
        freqs.append(freq)

    F = np.array(freqs[0:len(Fth)])
    print(f'Freqs : {freqs}')

