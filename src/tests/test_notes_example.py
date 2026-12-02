import sympy as sp

from assistant.classifier import analyze
from assistant.parser import parse_ode
from checks import is_zero
from methods.constant_coefficients import apply_L, constant_coeff_basis
from methods.first_order_equations import first_order_linear, separable
from methods.power_series import legendre_series, power_series_solution
from methods.variation_of_parameters import reduction_of_order, variation_of_parameters
from methods.wronksian_undetermined_coefficients import undetermined_coefficients, wronskian

x, Y = sp.symbols("x Y")


def test_lecture1_linear():
    sol = first_order_linear(x**3, x**3)
    assert is_zero(sol.diff(x) + x**3 * sol - x**3)


def test_lecture1_separable():
    _, explicit = separable(1 / (1 + Y**2), 2 * x)
    assert sp.tan(sp.Symbol("C1") + x**2) in explicit


def test_lecture3_char_poly_complex_roots():
    assert set(constant_coeff_basis([4, 0])) == {sp.cos(2 * x), sp.sin(2 * x)}


def test_lecture4_wronskian():
    assert wronskian([1, sp.exp(x), sp.exp(-x)]) == 2


def test_lecture4_guess_cos3x():
    yp = undetermined_coefficients([1, 3, 2], sp.cos(3 * x))
    assert sp.simplify(yp - (-sp.Rational(17, 613) * sp.cos(3 * x) - sp.Rational(18, 613) * sp.sin(3 * x))) == 0


def test_lecture5_variation_tan():
    b = 6 * sp.tan(3 * x)
    yp = variation_of_parameters(constant_coeff_basis([9, 0]), b)
    assert is_zero(apply_L([9, 0], yp) - b)


def test_lecture5_reduction_of_order():
    y2 = reduction_of_order(-(2 * x + 1) / x, (x + 1) / x, sp.exp(x))
    assert sp.simplify(y2 / (x**2 * sp.exp(x))).is_number


def test_lecture5_series_sin():
    c, _, _ = power_series_solution(sp.sin(x), x, N=7)
    c0, c1 = sp.symbols("c0 c1")
    assert c[5] == c0 / 40 + c1 / 30 and c[6] == c0 / 180 + c1 / 60


def test_lecture6_legendre_polynomial():
    even, _ = legendre_series(2, N=8)
    assert even == 1 - 3 * x**2


def test_parser_and_classifier():
    A = analyze(parse_ode("y'' + 9y = 6tan(3x)"))
    names = [m for m, _ in A.methods]
    assert A.order == 2 and A.linear and A.constant
    assert "variation" in names and "undetermined" not in names

def test_power_series_offered_for_constant_coefficients():
    A = analyze(parse_ode("y'' + y = 0"))
    names = [m for m, _ in A.methods]
    assert "char_poly" in names and "power_series" in names


def test_power_series_y_pp_plus_y_is_cos_and_sin():
    _, y0, y1 = power_series_solution(0, 1, N=10)
    assert y0 == sp.series(sp.cos(x), x, 0, 10).removeO()
    assert y1 == sp.series(sp.sin(x), x, 0, 10).removeO()


def test_power_series_non_homogeneous():
    # y'' + y = x with y(0)=0, y'(0)=1 is exactly y = x
    c, _, _ = power_series_solution(0, 1, N=8, b=x)
    c0, c1 = sp.symbols("c0 c1")
    assert sum(ck * x**k for k, ck in enumerate(c)).subs({c0: 0, c1: 1}) == x


def test_solve_runs_only_chosen_methods():
    from assistant.solver import solve
    R = solve("y'' + y = 0", methods=["power_series"])
    assert [r.name for r in R.methods] == ["power_series"]
    assert {n for n, _ in R.available} >= {"char_poly", "power_series"}
