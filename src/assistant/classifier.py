from dataclasses import  dataclass, field

import sympy as sp
from methods.wronksian_undetermined_coefficients import _parse_term

x = sp.symbols('x')
y = sp.Function('y')
Y = sp.symbols('Y')
Z = sp.symbols('Z')

@dataclass
class Analysis:
    ode: sp.Eq
    order: int
    linear: bool
    coeffs: list | None = None
    b: sp.Expr | None = None
    constant : bool = False
    G: sp.Expr | None = None
    F2: sp.Expr | None = None
    methods: list = field(default_factory=list)

def _to_symbols(expr, order):
    ds = sp.symbols(f"d0:{order + 1}")
    pairs = [(y(x).diff(x, k), ds[k]) for k in range(order, 0, -1)] + [(y(x), ds[0])]
    return expr.subs(pairs), ds

def analyze(ode: sp.Eq) -> Analysis:
    F = sp.expand(ode.lhs - ode.rhs)
    order = max((d.derivative_count for d in F.atoms(sp.Derivative)), default=0)
    Fs, ds = _to_symbols(F, order)

    linear = Fs.is_polynomial(*ds) and sp.Poly(Fs, *ds).total_degree() <= 1
    A = Analysis(ode, order, linear)

    if linear:
        q = [Fs.coeff(d) for d in ds]
        b = -Fs.subs({d : 0 for d in ds})
        A.coeffs = [sp.simplify(qk / q[-1]) for qk in q[:-1]]
        A.b = sp.simplify(b / q[-1])
        A.constant = all(not a.has(x) for a in A.coeffs)

    if order == 1:
        sols = sp.solve(Fs, ds[1])
        if len(sols) == 1:
            A.G = sols[0].subs(ds[0], Y)

    if order == 2 and not Fs.has(ds[0]):
        sols = sp.solve(Fs, ds[2])
        if len(sols) == 1:
            A.F2 = sols[0].subs(ds[1], Z)

    A.methods = _suggest(A)
    return A

def _is_homogeneous_rhs(G):
    lam = sp.symbols("lambda", positive=True)
    return sp.simplify(G.subs({x: lam * x, Y: lam * Y}, simultaneous=True) - G) == 0

def _in_guess_table(b):
    return all(_parse_term(t) is not None for t in sp.Add.make_args(sp.expand(b)))

def _suggest(A: Analysis):
    m = []
    if A.order == 1:
        if A.linear:
            m.append(("first_order_linear",
                      f"linear: y' + a(x)y = b(x) with a = {A.coeffs[0]}, b = {A.b}. "
                      f"Multiply by the integrating factor e^(∫a dx)."))
        if A.G is not None and sp.separatevars(A.G, symbols=[x, Y], dict=True) is not None:
            m.append(("separable", f"y' = {A.G.subs(Y, y(x))} splits into p(x)·q(y)."))
        if A.G is not None and A.G.has(Y) and _is_homogeneous_rhs(A.G):
            m.append(("homogeneous", "y' = G(x,y) with G(λx,λy) = G(x,y): substitute u = y/x."))

    if A.F2 is not None:
        m.append(("missing_y", "y itself does not appear: substitute z = y' to get a 1st-order ODE."))

    if A.linear and A.order >= 2 and A.constant:
        m.append(("char_poly", "linear with constant coefficients: try y = e^(λx), "
                               "roots of the characteristic polynomial give y_h."))
        if A.b != 0:
            if _in_guess_table(A.b):
                m.append(("undetermined", f"b(x) = {A.b} is in the guessing table."))
            m.append(("variation", "variation of parameters always works once y_h is known "
                                   "(u_i' from Cramer's rule)."))

    if A.linear and A.order == 2:
        a0, a1 = A.coeffs
        if all(_finite_at_0(f) for f in (a0, a1, A.b)):
            extra = "" if A.b == 0 else ", expand b(x) too"
            m.append(("power_series", f"coefficients analytic at x0 = 0: "
                                      f"y = Σ c_k x^k{extra} and solve the recurrence."))
        if not A.constant and A.b == 0:
            m.append(("reduction", "if you can guess one solution φ, reduction of order (y = uφ) "
                                   "gives the second one."))

    if A.linear and A.constant and (A.b == 0 or _in_guess_table(A.b)):
        m.append(("laplace", "constant coefficients: transform, solve for Y(s) algebraically, "
                             "partial fractions, inverse transform. C_k = y^(k-1)(0)."))
    return m

def _finite_at_0(f):
    try:
        return bool(sp.limit(f, x, 0).is_finite)
    except Exception:
        return False

def describe(A: Analysis) -> str:
    kind = "linear" if A.linear else "non-linear"
    lines = [f"order {A.order}, {kind}"]
    if A.linear:
        lines[0] += ", constant coefficients" if A.constant else ", variable coefficients"
        lines[0] += ", homogeneous" if A.b == 0 else f", non-homogeneous (b(x) = {A.b})"
    return "\n".join(lines)