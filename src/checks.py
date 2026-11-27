import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

x = sp.symbols('x')
y = sp.Function('y')

def is_zero(expr, points=(-0.7, 0.3, 1.1, 2.3)):
    if sp.simplify(expr) == 0:
        return True
    return all(abs(complex(sp.N(expr.subs(x, p)))) < 1e-9 for p in points)


def check(ode, sol):
    return sp.checkodesol(ode, sp.Eq(y(x), sol))[0]


def numeric_vs_exact(rhs, exact, y0, x_span, plot=False):
    xs = np.linspace(*x_span, 200)
    res = solve_ivp(rhs, x_span, y0, t_eval=xs, rtol=1e-10, atol=1e-12)
    f = sp.lambdify(x, exact, "numpy")
    err = np.max(np.abs(f(res.t) - res.y[0]))
    if plot:
        import matplotlib.pyplot as plt
        plt.plot(res.t, f(res.t), label="exact")
        plt.plot(res.t, res.y[0], "--", label="numeric")
        plt.legend(); plt.grid(); plt.show()
    return err