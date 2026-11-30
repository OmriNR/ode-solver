import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp


x = sp.symbols('x')
Y = sp.symbols('Y')
C = sp.symbols("C1:10")

def slope_field(G, x_range=(-3, 3), y_range=(-3, 3), starts=None, n=21, save=None, show=True):
    g = sp.lambdify((x, Y), G, "numpy")
    X, YY = np.meshgrid(np.linspace(*x_range, n), np.linspace(*y_range, n))
    S = np.broadcast_to(np.asarray(g(X, YY), dtype=float), X.shape)
    L = np.sqrt(1 + S**2)
    fig, ax = plt.subplots(figsize=(7,6))
    ax.quiver(X, YY, 1 / L, S / L, angles="xy", color="0.6", width=0.003)

    if starts is None:
        starts = [(0.0, y0) for y0 in np.linspace(*y_range, 7)]

    for x0, y0 in starts:
        for end in (x_range[1], x_range[0]):
            sol = solve_ivp(lambda s, u: [g(s, u[0])], (x0, end), [y0], max_step=0.05, events=_blow_up(y_range))
            ax.plot(sol.t, sol.y[0], lw=1.6)
        ax.plot(x0, y0, "ko", ms=3)

    ax.set(xlim=x_range, ylim=y_range, xlabel="x", ylabel="y", title=f"y' = {G.subs(Y, sp.Symbol('y'))}")
    ax.grid(alpha=0.3)
    return _finish(fig, save, show)

def _blow_up(y_range, factor=3):
    span = factor * max(abs(y_range[0]), abs(y_range[1]))
    ev = lambda s, u: span - abs(u[0])
    ev.terminal = True
    return ev

def solution_family(general, values=(-2, -1, -0.5, 0, 0.5, 1, 2), x_range=(-3,3), save=None, show=True):
    consts = sorted(general.free_symbols & set(C), key=str)
    xs = np.linspace(*x_range, 400)
    fig, ax = plt.subplots(figsize=(7, 5))
    for v in values:
        expr = general.subs({c: v if i == 0 else 1 for i, c in enumerate(consts)})
        f = sp.lambdify(x, expr, "numpy")
        with np.errstate(all="ignore"):
            ys = np.broadcast_to(np.asarray(f(xs), dtype=complex).real, xs.shape)
        ax.plot(xs, ys, label=f"{consts[0]} = {v}" if consts else None)
    ax.set(xlabel="x", ylabel="y", title=f"y = {general}")
    ax.legend(); ax.grid(alpha=0.3)

    return _finish(fig, save, show)
    
def _finish(fig, save, show = True):
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=120)
        plt.close()
    if show and not save:
        plt.show()
    return fig