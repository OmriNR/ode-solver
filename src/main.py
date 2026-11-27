import numpy as np
import sympy as sp
from methods.first_order_equations import first_order_linear, separable, homogeneous_first_order, second_order_missing_y
from methods.constant_coefficients import constant_coeff_basis, char_poly, general_solution, apply_L
from methods.wronksian_undetermined_coefficients import wronskian, undetermined_coefficients
from methods.variation_of_parameters import variation_of_parameters, reduction_of_order
from methods.power_series import power_series_solution, legendre_series
from checks import check, is_zero, numeric_vs_exact

x = sp.symbols('x')
y = sp.Function('y')
Y = sp.symbols('Y')

def title(s):
    print("\n" + "═" * 70 + "\n" + s + "\n" + "═" * 70)


def main():
    title("1. First-order linear (integrating factor)")
    for a, b in [(x**3, x**3), (-2 * x, 1)]:
        sol = first_order_linear(a, b)
        ode = sp.Eq(y(x).diff(x) + a * y(x), b)
        print(f"y' + ({a})y = {b}  →  y = {sol}   ✓{check(ode, sol)}")

    title("2. Separable: y' = 2x(1+y²)")
    implicit, explicit = separable(1 / (1 + Y**2), 2 * x)
    print(implicit, " →  y =", explicit)

    title("3. Homogeneous: 2xy y' = x² - y²")
    implicit, sols = homogeneous_first_order(2 * x * Y, x**2 - Y**2)
    print("in u = y/x:", implicit)
    for s in sols:
        print("  y =", s, "  ✓", check(sp.Eq(2 * x * y(x) * y(x).diff(x), x**2 - y(x)**2), s))

    title("4. Second order with y missing: y'' = g - k y'")
    g, k = sp.symbols("g k", positive=True)
    Z = sp.symbols("Z")
    for s in second_order_missing_y(g - k * Z):
        print("  y =", s, "  ✓", check(sp.Eq(y(x).diff(x, 2), g - k * y(x).diff(x)), s))

    title("5. Constant coefficients (characteristic polynomial)")
    for coeffs in ([6, -7], [4, 0], [1, 1], [0, 0, 0], [1, 3, 2], [1, 2], [4, 0, 4, 0]):
        basis = constant_coeff_basis(coeffs)
        print(f"P(t) = {char_poly(coeffs)}:  y = {general_solution(basis)}")

    title("6. Wronskian")
    print("W(1, e^x, e^-x) =", wronskian([1, sp.exp(x), sp.exp(-x)]))
    print("W(cos3x, sin3x)  =", wronskian([sp.cos(3 * x), sp.sin(3 * x)]))

    title("7. Undetermined coefficients")
    examples = [
        ([1, 3, 2], sp.cos(3 * x)),                 # y''' + 2y'' + 3y' + y = cos3x
        ([9, 0], sp.sin(3 * x)),                    # resonance → multiplied by x
        ([-6, 1], x**2 * sp.exp(2 * x) + 5),        # y'' + y' - 6y
    ]
    for coeffs, b in examples:
        yp = undetermined_coefficients(coeffs, b)
        ok = is_zero(apply_L(coeffs, yp) - b)
        print(f"P = {char_poly(coeffs)}, b = {b}\n   y_p = {yp}   ✓{ok}")

    title("8. Variation of parameters")
    for coeffs, b in [([9, 0], 6 * sp.tan(3 * x)), ([0, -1, 0], 2 / (sp.exp(x) + sp.exp(-x)))]:
        basis = constant_coeff_basis(coeffs)
        yp = variation_of_parameters(basis, b)
        ok = is_zero(apply_L(coeffs, yp) - b)
        print(f"P = {char_poly(coeffs)}, b = {b}\n   y_p = {yp}   ✓{ok}")

    title("9. Reduction of order: y'' - (2x+1)/x y' + (x+1)/x y = 0, φ = e^x")
    y2 = reduction_of_order(-(2 * x + 1) / x, (x + 1) / x, sp.exp(x))
    print("second solution:", y2)

    title("10. Power series")
    _, y0, y1 = power_series_solution(sp.sin(x), x, N=7)
    print("y'' + sin(x) y' + x y = 0:\n  y = c0·(", y0, ") + c1·(", y1, ")")
    _, y0, y1 = power_series_solution(0, -x, N=8)
    print("Airy y'' - xy = 0:\n  y = c0·(", y0, ") + c1·(", y1, ")")
    _, y0, y1 = power_series_solution(-2 * x / (1 - x**2), 2 * 3 / (1 - x**2), N=7)
    print("Legendre α=2 (general recurrence):  even:", y0, "  odd:", y1)
    for al in (1, 2, 3):
        print(f"Legendre α={al} (special recurrence): ", legendre_series(al, N=8))

    title("11. Check vs SymPy's dsolve and numerics")
    ode = sp.Eq(y(x).diff(x) + 2 * y(x), sp.exp(x))
    print("classify_ode:", sp.classify_ode(ode, y(x))[:3])
    exact = sp.dsolve(ode, y(x), ics={y(0): 1}).rhs
    err = numeric_vs_exact(lambda s, u: -2 * u + np.exp(s), exact, [1], (0, 3))
    print("y' + 2y = e^x, y(0)=1:", exact, "  max numeric error:", err)

if __name__ == "__main__":
    main()