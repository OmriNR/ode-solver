import sympy as sp

x = sp.symbols('x')
C = sp.symbols("C1:10")
t = sp.symbols("t")

def char_poly(coeffs):
    n = len(coeffs)
    return  t**n + sum(a * t**k for k, a in enumerate(coeffs))

def char_roots(coeffs):
    P = char_poly(coeffs)
    n = len(coeffs)
    r = sp.roots(P, t, cubics=False, quartics=False)
    if sum(r.values()) == n:
        return r
    numeric = {}
    for root in sp.Poly(P, t).nroots(n=10):
        root = sp.Float(sp.re(root), 6) + sp.I * sp.Float(sp.im(root), 6)
        key = next((k for k in numeric if abs(complex(k) - complex(root)) < 1e-6), root)
        numeric[key] = numeric.get(key, 0) + 1
    return numeric

def constant_coeff_basis(coeffs):
    basis = []
    for lam, m in char_roots(coeffs).items():
        a, b = sp.re(lam), sp.im(lam)
        if b == 0:
            basis += [x**k * sp.exp(a * x) for k in range(m)]
        elif b > 0:
            basis += [x**k * sp.exp(a * x) * sp.cos(b * x) for k in range(m)]
            basis += [x**k * sp.exp(a * x) * sp.sin(b * x) for k in range(m)]
    return basis

def general_solution(basis, yp=0):
    return yp + sum(c * phi for c, phi in zip(C, basis))

def apply_L(coeffs, f):
    n = len(coeffs)
    return sp.diff(f, x, n) + sum(a * sp.diff(f, x, k) for k, a in enumerate(coeffs))

