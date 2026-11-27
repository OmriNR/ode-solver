import sympy as sp

x = sp.symbols('x')
y = sp.Function('y')
Y = sp.symbols('Y')
C = sp.symbols("C1:10")

def first_order_linear(a, b):
    A = sp.integrate(a, x)
    mu = sp.exp(A)
    B = sp.integrate(sp.simplify(mu * b), x)
    return sp.simplify(B / mu) + C[0] * sp.simplify(1/ mu)

def separable(f, g, var=Y):
    F = sp.integrate(f, var)
    G = sp.integrate(g, x)
    implicit = sp.Eq(F, G + C[0])

    try:
        explicit = sp.solve(implicit, var)
    except NotImplementedError:
        explicit = []
    return implicit, explicit

def is_homogeneous_function(h):
    lam = sp.symbols("lambda", positive=True)
    scaled = h.subs({x : lam * x, Y: lam * Y}, simultaneous=True)
    ratio = sp.simplify(scaled / h)
    if ratio.free_symbols - {lam}:
        return None
    deg = sp.simplify(sp.log(ratio) / sp.log(lam))
    return deg if deg.is_number else None

def homogeneous_first_order(f, g):
    kf, kg = is_homogeneous_function(f), is_homogeneous_function(g)
    assert kf is not None and kf == kg

    u = sp.symbols("u")
    h = sp.simplify((g/f).subs(Y, u * x))
    assert x not in h.free_symbols

    implicit_u , sols_u = separable(1/ (h-u), 1 / x, var=u)
    return implicit_u, [sp.simplify(x * s) for s in sols_u]

def second_order_missing_y(F):
    Z = sp.symbols("Z")
    parts = sp.separatevars(F, symbols=[x, Z], dict=True)
    assert parts is not None
    p = parts["coeff"] * parts[x]
    q = parts[Z]
    _, z_sols = separable(1 / q, p, var=Z)
    D = C[1]
    return [sp.simplify(sp.integrate(z, x)) + D for z in z_sols]