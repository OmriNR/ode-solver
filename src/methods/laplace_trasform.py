import sympy as sp

x = sp.symbols("x")
s = sp.symbols("s", positive=True)
C = sp.symbols("C1:10")

def laplace(f):
    return sp.laplace_transform(f,x,s,noconds=True)

def inverse_laplace(F):
    parts = sp.apart(sp.together(F), s)
    f = sum(sp.inverse_laplace_transform(p,s,x) for p in sp.Add.make_args(parts))
    return f.replace(sp.Heaviside, lambda *args: 1)

def s_poly(coeffs):
    n = len(coeffs)
    return s**n + sum(a * s**k for k,a in enumerate(coeffs))

def initial_terms(coeffs):
    full = list(coeffs) + [1]
    return sum(full[k] * sum(s ** (k - 1 - j) * C[j] for j in range(k))
               for k in range(1, len(full)))

def laplace_solve(coeffs, b):
    B = laplace(b) if b != 0 else 0
    Y = sp.factor(sp.together((B + initial_terms(coeffs)) / s_poly(coeffs)))

    parts = sp.apart(Y, s)
    y = inverse_laplace(parts)
    return Y, parts, sp.expand(sp.simplify(y))