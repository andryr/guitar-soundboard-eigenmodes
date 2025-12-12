def reissner_mindlin(lx, ly, h, E, nu, rho, nx, ny, degree=3, nev=4, min_freq=5.0, tol=1e-15, max_it=10000):
    print('----Reissner-Mindlin----')
    print(f'h={h}')
    lambda_ = (nu*E)/((1+nu)*(1-2*nu))
    mu = E/(2*(1+nu))
    D = E*h**3 / (12*(1 - nu**2))

    # Mesh
    print("Mesh")
    mesh = RectangleMesh(
        p0=Point(-0.5*lx, -0.5*ly), p1=Point(0.5*lx, 0.5*ly), nx=nx, ny=ny)
    V = VectorFunctionSpace(mesh, 'P', degree, dim=3)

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
    solver.parameters['tolerance'] = tol
    solver.parameters['maximum_iterations'] = max_it
    
    num_eig = 40
    F = []
    while len(F) < nev:
        freqs = [] # list of eigenvalues
        solver.solve(num_eig)
        num_eig_cv = solver.get_number_converged()
        print(f'{num_eig_cv} eigenvalues converged')  
        for i in range(num_eig_cv):
            eigval, _, eigvec, _ = solver.get_eigenpair(i)
            freq = sqrt(eigval) / (2*pi)
            # print(f"Eigen value : {eigval}, freq : {freq} nondim freq : {sqrt(eigval) * lx ** 2 * sqrt(rho * h / D)}")
            if freq > min_freq:
                freqs.append(freq)

        F = np.array(freqs[0:nev])
        num_eig *= 2
    print(f'Done!')
    return np.array(freqs)


from fenics import *
import numpy as np
from matplotlib import pyplot as plt
import time

# Parameters
tol = 1e-15 # tolerance for eigenvalue solver
max_eigsolv_it = 100000 # maximum number of iterations for eigenvalue solver

lx = 1.0
ly = 1.0
E = 205e9
nu = 0.25
rho = 2400
lambda_ = (nu*E)/((1+nu)*(1-2*nu))
mu = E/(2*(1+nu))

H = [0.0005]

F_KL = np.zeros((len(H), 4))
F_RM = np.zeros((len(H), 4))
for (i, h) in enumerate(H):
    D = E*h**3 / (12*(1 - nu**2))
    F_KL[i, :] = np.array([36.0, 74.296, 74.297, 108.592]) /(lx**2 *  sqrt(rho * h / D)) / (2*np.pi)
    # F_RM[i, :] = reissner_mindlin(lx, ly, h, E, nu, rho, 100, 100, 5, tol=tol, nev=10, max_it=max_eigsolv_it, min_freq=1.0)[0:4]

def assemble_matrices(lx, ly, h, degree, nx, ny, nz, quad_deg=None, max_dof=None):
    print(f'h={h}')
    mesh = BoxMesh.create([Point(-0.5*lx, -0.5*ly, -0.5*h), Point(0.5*lx, 0.5*ly, 0.5*h)],[ nx, ny, nz], CellType.Type.hexahedron)
    #mesh = BoxMesh(Point(-0.5*lx, -0.5*ly, -0.5*h), Point(0.5*lx, 0.5*ly, 0.5*h), nx, ny, nz)
    print(f'max diam={mesh.hmax()}')
    print(f'Number of vertices : {mesh.num_vertices()}')

    V = VectorFunctionSpace(mesh, 'CG', degree, dim=3)
    print(f"Dof : {V.dim()}")
    if max_dof is not None and V.dim() > max_dof:
        return None

    # Dirichlet condition
    class Clamped(SubDomain):
        def inside(self, x, on_boundary):
            return on_boundary and (near(x[0], -0.5*lx) or near(x[0], 0.5*lx) or near(x[1], -0.5*ly) or near(x[1], 0.5*ly))


    def epsilon(u):
        grad_u = grad(u)
        return as_vector([grad_u[0, 0], grad_u[1, 1], grad_u[2, 2], grad_u[1, 2] + grad_u[2, 1], grad_u[0, 2] + grad_u[2, 0], grad_u[0, 1] + grad_u[1, 0]]) 

    clamped_bdr = Clamped()
    bc = DirichletBC(V, Constant((0, 0, 0)), clamped_bdr)

    # Stiffness tensor
    C11 = lambda_ * np.ones((3, 3)) + 2*mu*np.identity(3)
    C22 = mu*np.identity(3)

    C = np.block([[C11, np.zeros((3, 3))],
              [np.zeros((3, 3)), C22]])
    C = as_matrix(C)

    u = TrialFunction(V)
    v = TestFunction(V)

    a = dot(C * epsilon(u), epsilon(v))*dx

    b = rho * dot(u, v)*dx

    A = PETScMatrix()
    B = PETScMatrix()

    print("Assembling matrices")

    dummy = v[0]*dx
    A = PETScMatrix()
    B = PETScMatrix()
    if quad_deg is None:
        assemble_system(a, dummy, bc, A_tensor=A)
        assemble_system(b, dummy, bc, A_tensor=B)
    
        # assemble_system(a, dummy, bc, A_tensor=A, form_compiler_parameters={'quadrature_scheme': 'canonical'})
        # assemble_system(b, dummy, bc, A_tensor=B, form_compiler_parameters={'quadrature_scheme': 'canonical'})
    else:
        assemble_system(a, dummy, bc, A_tensor=A, form_compiler_parameters = {"quadrature_degree": quad_deg})
        #assemble_system(b, dummy, bc, A_tensor=B, form_compiler_parameters = {"quadrature_degree": quad_deg})
        assemble_system(b, dummy, bc, A_tensor=B)

    return A, B

def solve_eig(A, B, nev, tol=1e-15, max_it=10):
    print("Solving eigenvalue problem")
    solver = SLEPcEigenSolver(A, B)
    solver.parameters['problem_type'] = 'pos_gen_non_hermitian'
    solver.parameters['spectral_transform'] = 'shift-and-invert'
    solver.parameters['spectral_shift'] = 1e-12
    solver.parameters['tolerance'] = tol
    solver.parameters['maximum_iterations'] = max_it

    freqs = []
    eigvecs = []
    solver.solve(nev)
    num_eig_cv = solver.get_number_converged()
    print(f'{num_eig_cv} eigenvalues converged')  
    for i in range(num_eig_cv):
        eigval, _, eigvec, _ = solver.get_eigenpair(i)
        freq = sqrt(eigval) / (2*pi)
        freqs.append(freq)
        eigvecs.append(eigvec)

    return np.array(freqs), eigvecs
    

A, B = assemble_matrices(lx, ly, h, degree=2, quad_deg=2, nx=10, ny=10, nz=1)
print ('Is A symmetric?', A.mat().isSymmetric(1e-10))
print ('Is B symmetric?', B.mat().isSymmetric(1e-10))

freqs, vecs = solve_eig(A, B, 200, tol=1e-15, max_it=1000)
print(freqs)
freqs = freqs[freqs > 1]
print(freqs)
print('Reference', F_KL, F_RM)
freqs = freqs[0:4]
err = np.abs(F_KL - freqs) / F_KL
print('Relative error', err)