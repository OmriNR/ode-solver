import sympy as sp
from dataclasses import dataclass, field

from assistant.classifier import Analysis, Y, analyze, describe
from assistant.parser import parse_ode
from checks import check, is_zero
from methods.constant_coefficients import apply_L, char_poly, constant_coeff_basis, general_solution
from methods.first_order_equations import (
    first_order_linear,
    homogeneous_first_order,
    second_order_missing_y,
    separable
)
from methods.laplace_trasform import laplace_solve

from methods.power_series import power_series_solution
from methods.variation_of_parameters import variation_of_parameters
from methods.wronksian_undetermined_coefficients import undetermined_coefficients

@dataclass
class Solution:
    expr: sp.Expr
    kind: str
    verified: bool | None


@dataclass
class MethodResult:
    name: str
    reason: str
    notes: list = field(default_factory=list)
    solutions: list = field(default_factory=list)
    error: str | None = None


@dataclass
class Report:
    ode: sp.Eq
    analysis: Analysis
    description: str
    methods: list
    available: list = field(default_factory=list)

x = sp.symbols('x')
y = sp.Function('y')

def _print_note(label, expr=None):
    print(f"  {label}" if expr is None else f"  {label} {expr}")

def run_method(name: str, A: Analysis, log=_print_note, series_terms: int = 8):
    if name == "first_order_linear":
        return [first_order_linear(A.coeffs[0], A.b)]

    if name == "separable":
        parts = sp.separatevars(A.G, symbols=[x, Y], dict=True)
        implicit, explicit = separable(1 / parts[Y], parts["coeff"] * parts[x])
        log("  implicit:", implicit)
        return explicit

    if name == "homogeneous":
        g, f = sp.fraction(sp.together(A.G))
        implicit_u, sols = homogeneous_first_order(f, g)
        log("  in u = y/x:", implicit_u)
        return sols

    if name == "missing_y":
        return second_order_missing_y(A.F2)

    if name == "char_poly":
        log("  P(t) =", sp.factor(char_poly(A.coeffs)))
        return [general_solution(constant_coeff_basis(A.coeffs))]

    if name == "undetermined":
        yp = undetermined_coefficients(A.coeffs, A.b)
        log("  y_p =", yp)
        return [general_solution(constant_coeff_basis(A.coeffs), yp)]

    if name == "variation":
        yp = variation_of_parameters(constant_coeff_basis(A.coeffs), A.b)
        log("  y_p =", yp)
        return [general_solution(constant_coeff_basis(A.coeffs), yp)]

    if name == "power_series":
        a0, a1 = A.coeffs
        c, _, _ = power_series_solution(a1, a0, N=series_terms, b=A.b)
        for k in range(2, len(c)):
            log(f"c{k} =", c[k])
        c0, c1 = sp.symbols("c0 c1")
        C1, C2 = sp.symbols("C1 C2")
        log("C1 = c0 = y(0),  C2 = c1 = y'(0)")
        y_series = sum(ck * x**k for k, ck in enumerate(c))
        return [sp.expand(y_series.subs({c0: C1, c1: C2}))]

    if name == "reduction":
        log("   (needs a known solution φ - call reduction_of_order(a1, a0, φ) yourself)")
        return []

    if name == "laplace":
        Ys, parts, sol = laplace_solve(A.coeffs, A.b)
        log("Y(s) =", Ys)
        log("partial fractions:", parts)
        log("C1 = y(0), C2 = y'(0), ...")
        return [sol]

    raise ValueError(name)

def verify(A: Analysis, sol, rhs=None) -> bool:
    if A.linear and A.order >= 2:
        rhs = A.b if rhs is None else rhs
        residual = apply_L(A.coeffs, sol) - rhs
        consts = sorted(residual.free_symbols - {x}, key=str)
        residual = residual.subs({c: sp.Rational(k + 2, 3) for k, c in enumerate(consts)})
        if not residual.has(sp.Float):
            return is_zero(residual)
        return all(abs(complex(sp.N(residual.subs(x, p)))) < 1e-4 for p in (-0.5, 0.2, 0.9))
    try:
        return bool(check(A.ode, sol))
    except Exception:
        return False


def solve(text: str, methods=None, series_terms: int = 8) -> Report:
    """Analyse the ODE and run the chosen methods (all applicable ones if methods is None)."""
    ode = parse_ode(text)
    A = analyze(ode)
    chosen = [(n, why) for n, why in A.methods if methods is None or n in methods]
    results = []
    for name, reason in chosen:
        r = MethodResult(name, reason)
        try:
            sols = run_method(name, A, log=lambda label, expr=None: r.notes.append((label, expr)),
                              series_terms=series_terms)
        except Exception as e:
            r.error = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
            results.append(r)
            continue
        for s in sols:
            if name == "power_series":
                r.solutions.append(Solution(s, "series", None))
            elif name == "char_poly" and A.b != 0:
                r.solutions.append(Solution(s, "y_h", verify(A, s, rhs=0)))
            else:
                r.solutions.append(Solution(s, "y", verify(A, s)))
        results.append(r)
    return Report(ode, A, describe(A), results, available=list(A.methods))

def sympy_reference(ode: sp.Eq):
    hints = sp.classify_ode(ode, y(x))
    try:
        return hints, sp.dsolve(ode, y(x)), None
    except Exception as e:
        return hints, None, str(e)

def explain(text: str, compare_with_sympy: bool = True, methods=None, series_terms: int = 8):
    R = solve(text, methods, series_terms)
    print("\nODE:"); sp.pprint(R.ode)
    print("\nType:", R.description)
    if not R.available:
        print("No method from the notes fits. (Yet! Add one in methods/ and in classifier.py)")
    for r in R.methods:
        print(f"\n▶ {r.name}: {r.reason}")
        for label, expr in r.notes:
            _print_note(label, expr)
        if r.error:
            print(f"   ✗ failed: {r.error}")
        for s in r.solutions:
            mark = "✓" if s.verified else "✗"
            if s.kind == "series":
                print(f"   y ≈ {s.expr}   [truncated series]")
            elif s.kind == "y_h":
                print(f"   y_h = {s.expr}   [{mark} solves L(y)=0]")
            else:
                print(f"   y = {s.expr}   [{mark}]")
    if compare_with_sympy:
        hints, sol, err = sympy_reference(R.ode)
        print("\nSymPy classify_ode:", hints)
        print("SymPy dsolve:    ", sol if err is None else f"failed:{err}")
    return R.analysis
