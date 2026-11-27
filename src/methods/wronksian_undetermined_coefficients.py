import sympy as sp
from methods.constant_coefficients import char_roots, apply_L

x = sp.symbols('x')

def wronskian_matrix(funcs):
    n = len(funcs)
    return sp.Matrix(n,n, lambda k, j: sp.diff(funcs[j], x, k))

def wronskian(funcs):
    return sp.simplify(wronskian_matrix(funcs).det())

def _parse_term(term):
    poly, lam, alpha, trig = sp.Integer(1), sp.Integer(0), sp.Integer(0), None
    for factor in sp.Mul.make_args(term):
        if isinstance(factor, sp.exp):
            lam += sp.diff(factor.args[0],
 x)
        elif isinstance(factor, (sp.cos, sp.sin)) and trig is None:
            alpha, trig = sp.diff(factor.args[0], x), type(factor)
        elif factor.is_polynomial(x):
            poly *= factor
        else:
            return  None
    if not (lam.is_number and alpha.is_number):
        return None
    return poly, lam, alpha, trig

def undetermined_coefficients(coeffs, b):
    roots = char_roots(coeffs)
    yp_total = 0
    for term in sp.Add.make_args(sp.expand(b)):
        parsed = _parse_term(term)
        if parsed is None:
            raise ValueError(f"{term} is not in the table - use variation_of_parameters")
        poly, lam, alpha, _ = parsed
        d = sp.degree(poly, x) if poly.has(x) else 0
        s = sum(m for r, m in roots.items()
                if abs(complex(r) - complex(lam + sp.I * alpha)) < 1e-9)

        A = sp.symbols(f"A0:{d + 1}")
        B = sp.symbols(f"B0:{d + 1}")
        polyA = sum(A[k] * x ** k for k in range(d + 1))
        polyB = sum(B[k] * x ** k for k in range(d + 1))
        if alpha == 0:
            guess, unknowns = x ** s * polyA * sp.exp(lam * x), A
        else:
            guess = x ** s * sp.exp(lam * x) * (polyA * sp.cos(alpha * x) + polyB * sp.sin(alpha * x))
            unknowns = A + B

        residual = sp.expand(sp.simplify((apply_L(coeffs, guess) - term) * sp.exp(-lam * x)))
        if alpha == 0:
            equations = sp.Poly(residual, x).coeffs()
        else:
            cs, sn = sp.symbols("cs sn")
            residual = residual.subs({sp.cos(alpha * x): cs, sp.sin(alpha * x): sn})
            equations = sp.Poly(residual, x, cs, sn).coeffs()
        sol = sp.solve(equations, unknowns, dict=True)[0]
        yp_total += guess.subs(sol).subs({u: 0 for u in unknowns})
    return sp.simplify(yp_total)
