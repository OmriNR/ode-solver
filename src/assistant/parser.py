import re
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations
)

x = sp.symbols('x')
y = sp.Function('y')

_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)
_NAMES = {f"D{n}": (y(x).diff(x, n) if n else y(x)) for n in range(10)}
_NAMES |= {"x": x, "e": sp.E, "pi": sp.pi}

def parse_expression(text: str, extra: dict | None = None) -> sp.Expr:
    names = dict(_NAMES) | (extra or {})
    return parse_expr(text, local_dict=names, transformations=_TRANSFORMS)

def parse_ode(text: str) -> sp.Eq:
    s = re.sub(r"y('*)", lambda m: f" D{len(m.group(1))} ", text)
    lhs, _, rhs = s.partition("=")
    return sp.Eq(parse_expression(lhs), parse_expression(rhs or "0"))

