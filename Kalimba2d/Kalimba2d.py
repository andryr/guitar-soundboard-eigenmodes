from fenics import *
import numpy as np
#from matplotlib import pyplot as plt

# Parameters
save_pvd = False
L = np.array([0.0563, 0.001])
nvtx = 100000
c = 340.0
fe = 44100.0
fMax = 1.5e4
delta = c/(10*fMax)
frappe = 0.5
sigma = 0.5

E = 205e9
nu = 0.3
rho = 7800

lambda_ = (nu*E)/((1+nu)*(1-2*nu))
mu = E/(2*(1+nu))

# Mesh
dim_sum = L[0] + L[1]
nx = int(round(sqrt(L[0] * nvtx / L[1])))
ny = int(round(sqrt(L[1] * nvtx / L[0])))
print(f"nx={nx}, ny={ny}")
mesh = RectangleMesh(
    p0=Point(-0.5*L[0], -0.5*L[1]), p1=Point(0.5*L[0], 0.5*L[1]), nx=nx, ny=ny)
V = VectorFunctionSpace(mesh, 'P', 1, dim=2)


# Dirichlet condition
def boundary(x, on_boundary):
    return near(x[0], -L[0]/2)


bc = DirichletBC(V, Constant((0, 0)), boundary)

# Variational problem
# C = np.array([[1 - nu*E, nu*E, 0],
#               [nu*E, 1 - nu*E, 0],
#               [0, 0, E/2*(1-2*nu)]])
# C *= 1.0 / ((1+nu)*(1-2*nu))
C = np.array([[275961538461.538, 118269230769.231	, 118269230769.231],
     [118269230769.231,	275961538461.538,	118269230769.231],
     [118269230769.231,	118269230769.231,	275961538461.538]])
C = as_matrix(C)
print(C)


def epsilon(u):
    grad_u = grad(u)
    return as_vector([grad_u[0, 0], grad_u[1, 1], grad_u[0, 1] + grad_u[1, 0]])


u = TrialFunction(V)
v = TestFunction(V)

a = dot(1.0 / rho * C * epsilon(u), epsilon(v))*dx
b = dot(u, v)*dx

# Eigenvalue problem
# A = PETScMatrix()
# B = PETScMatrix()
# assemble(a, tensor=A)
# bc.apply(A)
# assemble(b, tensor=B)
#bc.apply(B)

dummy = v[0]*dx
A = PETScMatrix()
assemble_system(a, dummy, bc, A_tensor=A)
B = PETScMatrix()
assemble_system(b, dummy, bc, A_tensor=B)

# print ('Is symmetric?', A.mat().isSymmetric(1e-10))

def plot_sol(sol, index, xmin, xmax, ymin, ymax, nx, ny):
    img = np.zeros((nx * ny,))
    xspace = np.linspace(xmin, xmax, nx)
    yspace = np.linspace(ymin, ymax, ny)
    coords = np.transpose([np.tile(xspace, len(yspace)), np.repeat(yspace, len(xspace))])
    print(coords)
    u.eval(img, coords.flatten())
    print(img)
    #img = u(coords.flatten())
    # for (ix, x) in enumerate(xspace):
    #     for (iy, y) in enumerate(yspace):
    #         img[iy, ix] = sol(x,y)[index]
    plt.imshow(img.reshape((nx, ny)))
    plt.show()

solver = SLEPcEigenSolver(A, B)
solver.parameters['problem_type'] = 'gen_hermitian'
solver.parameters['spectral_transform'] = 'shift-and-invert'
solver.parameters['spectral_shift'] = 1e-5
solver.solve(20)
k = solver.get_number_converged()
print(f'{k} eigenvalues converged')
eigvecs = [] # list of eigenvectors
freqs = [] # list of eigenvalues
for i in range(k):
    eigval, _, eigvec, _ = solver.get_eigenpair(i)
    freq = sqrt(eigval) / (2*pi)
    print(f"Eigen value : {eigval}, freq : {freq}")
    u = Function(V)
    u.vector()[:] = eigvec
    # plot_sol(u, 0, -0.5*L[0], 0.5*L[0], -0.5*L[1], 0.5*L[1], 3000, 1000)
    # if w > 0 and freq > 1:
    #     plot(u, title=f"Eigen value : {w}, freq : {freq}")
    #     plt.axis("equal")
    #     #plt.axis([-0.5 * L[0], 0.5 * L[0], -0.5 * L[1], 0.5*L[1]])
    #     plt.axes().set_aspect('auto')
    #     plt.show()
    if freq > 1 and freq < fMax:
        if save_pvd:
            vtkfile = File(f'results/eigenvec_{i}.pvd')
            vtkfile << u
        eigvecs.append(eigvec)
        freqs.append(freq)


# Initial condition with RHS
print("Solving initial condition")
step = mesh.hmax()
theta = 0.9
F0 = 1.0
xf = [-L[0]/2+theta*L[0], L[1]/2]


class FExpression(UserExpression):
    def eval(self, value, x):
        value[0] = 0
        value[1] = np.exp(-1.0/(2*step**2) * np.linalg.norm(x - xf)**2)
    def value_shape(self):
        return (2,)

u = TrialFunction(V)
v = TestFunction(V)

f = FExpression()
L = -F0 / rho * 1.0 / (step*sqrt(2*pi)) * dot(f,v)*ds
u0 = Function(V)
solve(a == L, u0, bc)

# Project u0 on eigenvector base
B = B.mat()
q0 = B * u0.vector().vec()
A = []
for vn in eigvecs:
    vec = vn.vec()
    vec = vec / vec.norm(norm_type=3) # normalize by inf norm
    an = vec.dot(q0) / vec.dot(B * vec)
    A.append(an)

A = np.array(A)

# Build audio signal
A /= np.linalg.norm(A, np.inf)
sampling_rate = 44100
T = np.linspace(0, 1, num=sampling_rate)
S = np.zeros(T.shape)
for (an, fn) in zip(A, freqs):
    for i in range(len(T)):
        S[i] += an * cos(2*pi*fn * T[i])


from scipy.io.wavfile import write

write('results/kalimba2d1.wav', sampling_rate, S)

# Apply waveform
WF = lambda t : ((t<=0.02)*(t/0.02) +              # Attack
    (t>0.02) * (t<=0.025) * (2-t/0.02)  +   # Decay
    (t>0.025) * (t<=0.1)  * (0.75) +       # Sustain
    (t>0.1)  * (0.75*np.exp(-10*(t-0.1))) ) 

S *= WF(T)
write('results/kalimba2d2.wav', sampling_rate, S)
