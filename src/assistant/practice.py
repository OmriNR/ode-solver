import random

import sympy as sp

from assistant.parser import parse_expression
from methods.constant_coefficients import apply_L, char_poly, constant_coeff_basis, general_solution
from methods.wronksian_undetermined_coefficients import undetermined_coefficients, wronskian

x, t = sp.symbols("x t")
C = sp.symbols("C1:10")


def _ode_text(coeffs, b=0):
    n = len(coeffs)
    terms = ["y" + "'" * n] + [("" if a == 1 else f"{a}") + "y" + "'" * k
                               for k, a in reversed(list(enumerate(coeffs))) if a != 0]
    return " + ".join(terms).replace("+ -", "- ") + f" = {sp.sstr(b)}"


def random_constant_coeff(rng=random):
    """Pick the roots first, so the answer is nice. Three kinds, like in the notes."""
    kind = rng.choice(["distinct real", "repeated", "complex"])
    if kind == "distinct real":
        r1, r2 = rng.sample(range(-4, 5), 2)
        P = (t - r1) * (t - r2)
    elif kind == "repeated":
        r = rng.choice([-3, -2, -1, 1, 2, 3])
        P = (t - r) ** 2
    else:
        a, b = rng.choice([-2, -1, 0, 1, 2]), rng.choice([1, 2, 3])
        P = (t - a) ** 2 + b**2
    coeffs = sp.Poly(sp.expand(P), t).all_coeffs()[::-1][:-1]     # [a0, a1]
    return coeffs, kind


def random_rhs(coeffs, rng=random):
    return rng.choice([x, x**2 + 1, sp.exp(x), sp.exp(-2 * x), sp.sin(x), sp.cos(2 * x), x * sp.exp(x)])


def check_answer(coeffs, b, answer: sp.Expr):
    """A correct general solution must (1) solve the ODE for every value of the
    constants and (2) have n INDEPENDENT constants (Wronskian of ∂y/∂Ci ≠ 0)."""
    n = len(coeffs)
    consts = sorted(answer.free_symbols & set(C), key=str)
    if sp.simplify(apply_L(coeffs, answer) - b) != 0:
        return False, "it does not satisfy the equation (plug it in and see what's left)"
    if len(consts) != n:
        return False, f"order {n} ⇒ the general solution needs exactly {n} constants, you have {len(consts)}"
    parts = [sp.diff(answer, c) for c in consts]
    if sp.simplify(wronskian(parts)) == 0:
        return False, "your constants are not independent (Wronskian = 0)"
    return True, "correct!"


def hints(coeffs, b):
    yield f"Characteristic polynomial: P(t) = {char_poly(coeffs)}"
    yield f"Factored: {sp.factor(char_poly(coeffs))},  roots: {sp.roots(char_poly(coeffs), t)}"
    yh = general_solution(constant_coeff_basis(coeffs))
    yield f"y_h = {yh}"
    if b != 0:
        yield f"y_p (from the guessing table) = {undetermined_coefficients(coeffs, b)}"


def quiz(rounds=3, with_rhs=True, rng=random):
    score = 0
    for i in range(rounds):
        coeffs, kind = random_constant_coeff(rng)
        b = random_rhs(coeffs, rng) if with_rhs and rng.random() < 0.5 else 0
        print(f"\nQuestion {i + 1}:   {_ode_text(coeffs, b)}")
        print("Type y with constants C1, C2 (e.g. C1 e^(2x) + C2 x e^(2x)).  'h' = hint, 's' = show answer")
        hint_iter = hints(coeffs, b)
        while True:
            text = input("y = ").strip()
            if text == "h":
                print("  hint:", next(hint_iter, "no more hints - try 's'"))
                continue
            if text == "s":
                for h in hints(coeffs, b):
                    print("  ", h)
                break
            try:
                ans = parse_expression(text, {f"C{k}": C[k - 1] for k in range(1, 10)})
            except Exception as e:
                print("  couldn't parse that:", e)
                continue
            ok, why = check_answer(coeffs, b, ans)
            print("  ✓" if ok else "  ✗", why)
            if ok:
                score += 1
                print(f"  (root type was: {kind})")
                break
    print(f"\nScore: {score}/{rounds}")