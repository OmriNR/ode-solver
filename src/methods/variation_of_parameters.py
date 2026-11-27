import sympy as sp
from methods.wronksian_undetermined_coefficients import wronskian_matrix
from methods.first_order_equations import first_order_linear
x = sp.symbols('x')
C = sp.symbols("C1:10")

def variation_of_parameters(basis, b):
    n = len(basis)
    M = wronskian_matrix(basis)
    W = sp.simplify(M.det())
    rhs = sp.Matrix([0] * (n-1) + [b])
    yp = 0
    for i in range(n):
        Mi = M.copy()
        Mi[:, i] = rhs
        ui_prime = sp.simplify(Mi.det() / W)
        ui = sp.integrate(ui_prime, x)
        yp += ui * basis[i]
    return sp.simplify(yp)

def reduction_of_order(a1, a0, phi):
    assert sp.simplify(sp.diff(phi, x, 2) + a1 * sp.diff(phi, x) + a0 * phi) == 0
    a = sp.simplify((2 * sp.diff(phi, x) + a1 * phi) / phi)
    z = first_order_linear(a, 0).subs(C[0], 1)  # pick C = 1
    u = sp.integrate(z, x)
    return sp.simplify(u * phi)