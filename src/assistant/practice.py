import random

import sympy as sp

from assistant.parser import parse_expression
from methods.constant_coefficients import apply_L, char_poly, constant_coeff_basis, general_solution
from methods.laplace_trasform import initial_terms, laplace, laplace_solve, s, s_poly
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

# ------------------------------------------------------------ Laplace: IVPs

def random_ivp(rng=random):
    """A constant-coefficient ODE with initial conditions y(0), y'(0)."""
    coeffs, kind = random_constant_coeff(rng)
    b = random_rhs(coeffs, rng) if rng.random() < 0.5 else 0
    ics = [rng.randint(-3, 3) for _ in coeffs]
    return coeffs, b, ics, kind


def ivp_text(coeffs, b, ics):
    conds = ", ".join(f"y{chr(39) * k}(0) = {v}" for k, v in enumerate(ics))
    return f"{_ode_text(coeffs, b)},   {conds}"


def ivp_solution(coeffs, b, ics):
    _, _, sol = laplace_solve(coeffs, b)
    return sp.simplify(sol.subs(dict(zip(C, ics))))


def check_ivp_answer(coeffs, b, ics, answer: sp.Expr):
    """A correct IVP answer has no free constants, solves the ODE and matches every y^(k)(0)."""
    extra = answer.free_symbols - {x}
    if extra:
        return False, f"an IVP has ONE solution - find the constants ({', '.join(map(str, extra))}) from the initial conditions"
    if sp.simplify(apply_L(coeffs, answer) - b) != 0:
        return False, "it does not satisfy the equation (plug it in and see what's left)"
    for k, v in enumerate(ics):
        got = sp.simplify(sp.diff(answer, x, k).subs(x, 0))
        if got != v:
            return False, f"y{chr(39) * k}(0) should be {v}, yours gives {got}"
    return True, "correct!"


def laplace_hints(coeffs, b, ics):
    sub = dict(zip(C, ics))
    B = laplace(b) if b != 0 else 0
    P = s_poly(coeffs)
    I = sp.expand(initial_terms(coeffs).subs(sub))
    yield f"Transform the right side: B(s) = L{{{b}}} = {B}"
    yield f"Transform the left side: ({P})·Y(s) - ({I}) = {B}"
    Y = sp.factor(sp.together((B + I) / P))
    yield f"Solve for Y: Y(s) = {Y}"
    yield f"Partial fractions: Y(s) = {sp.apart(Y, s)}"
    yield f"Inverse transform: y = {ivp_solution(coeffs, b, ics)}"


def quiz_laplace(rounds=3, rng=random):
    score = 0
    for i in range(rounds):
        coeffs, b, ics, kind = random_ivp(rng)
        print(f"\nQuestion {i + 1}:   {ivp_text(coeffs, b, ics)}")
        print("Solve with the Laplace transform. Type y (no constants).  'h' = hint, 's' = show answer")
        hint_iter = laplace_hints(coeffs, b, ics)
        while True:
            text = input("y = ").strip()
            if text == "h":
                print("  hint:", next(hint_iter, "no more hints - try 's'"))
                continue
            if text == "s":
                for h in laplace_hints(coeffs, b, ics):
                    print("  ", h)
                break
            try:
                ans = parse_expression(text)
            except Exception as e:
                print("  couldn't parse that:", e)
                continue
            ok, why = check_ivp_answer(coeffs, b, ics, ans)
            print("  ✓" if ok else "  ✗", why)
            if ok:
                score += 1
                break
    print(f"\nScore: {score}/{rounds}")
