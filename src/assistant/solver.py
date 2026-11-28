import sympy as sp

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

from methods.power_series import power_series_solution
from methods.variation_of_parameters import variation_of_parameters
from methods.wronksian_undetermined_coefficients import undetermined_coefficients

x = sp.symbols('x')
y = sp.Function('y')

def run_method(name: str, A: Analysis):
    if name == "first_order_linear":
        return [first_order_linear(A.coeffs[0], A.b)]

    if name == "separable":
        parts = sp.separatevars(A.G, symbols=[x, Y], dict=True)
        implicit, explicit = separable(1 / parts[Y], parts["coeff"] * parts[x])
        print("  implicit:", implicit)
        return explicit

    if name == "homogeneous":
        g, f = sp.fraction(sp.together(A.G))
        implicit_u, sols = homogeneous_first_order(f, g)
        print("  in u = y/x:", implicit_u)
        return sols

    if name == "missing_y":
        return second_order_missing_y(A.F2)

    if name == "char_poly":
        print("  P(t) =", sp.factor(char_poly(A.coeffs)))
        return [general_solution(constant_coeff_basis(A.coeffs))]

    if name == "undetermined":
        yp = undetermined_coefficients(A.coeffs, A.b)
        print("  y_p =", yp)
        return [general_solution(constant_coeff_basis(A.coeffs), yp)]

    if name == "variation":
        yp = variation_of_parameters(constant_coeff_basis(A.coeffs), A.b)
        print("  y_p =", yp)
        return [general_solution(constant_coeff_basis(A.coeffs), yp)]

    if name == "power_series":
        a0, a1 = A.coeffs
        _, y0, y1 = power_series_solution(a1, a0, N=8)
        c0, c1 = sp.symbols("c0 c1")
        return [c0 *y0 + c1 * y1]

    if name == "reduction":
        print("   (needs a known solution φ - call reduction_of_order(a1, a0, φ) yourself)")
        return []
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

def explain(text: str, compare_with_sympy: bool = True):
    ode = parse_ode(text)
    print("\nOde:")
    sp.pprint(ode)
    A = analyze(ode)
    print("\nType:", describe(A))

    if not A.methods:
        print("No method from the notes fits. (Yet! Add one in methods/ and in classifier.py)")
    for name, reason in A.methods:
        print(f"\n▶ {name}: {reason}")
        try:
            sols = run_method(name, A)
        except Exception as e:  # a method failing is also a lesson
            print(f"   ✗ failed: {type(e).__name__}: {e}")
            continue
        for s in sols:
            if name == "power_series":
                print(f"   y ≈ {s}   [truncated series]")
            elif name == "char_poly" and A.b != 0:  # only the homogeneous part
                print(f"   y_h = {s}   [{'✓' if verify(A, s, rhs=0) else '✗'} solves L(y)=0]")
            else:
                print(f"   y = {s}   [{'✓' if verify(A, s) else '✗'}]")

    if compare_with_sympy:
        print("\nSymPy classify_ode:", sp.classify_ode(ode, y(x))[:4])
        try:
            print("SymPy dsolve:      ", sp.dsolve(ode, y(x)))
        except Exception as e:
            print("SymPy dsolve failed:", e)
    return A
