import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from scipy.integrate import RK45


x = sp.symbols('x')
Y = sp.symbols('Y')
C = sp.symbols("C1:10")


# ------------------------------------------------------------ numbers only (shared with the GUI)

def slope_function(G):
    """y' = G(x, Y) as a numpy function that always returns a float array."""
    g = sp.lambdify((x, Y), G, "numpy")

    def f(X, YY):
        with np.errstate(all="ignore"):
            out = np.asarray(g(X, YY), dtype=complex)
        out = np.where(np.abs(out.imag) < 1e-12, out.real, np.nan)
        return np.broadcast_to(out, np.broadcast(X, YY).shape).astype(float)
    return f


def slope_grid(G, x_range, y_range, n=21):
    """Grid points and slopes; undefined slopes are NaN."""
    X, YY = np.meshgrid(np.linspace(*x_range, n), np.linspace(*y_range, n))
    return X, YY, slope_function(G)(X, YY)


def integral_curve(G, x0, y0, x_range, y_range, max_steps=2000):
    """The solution through (x0, y0), in both directions. Each direction stops when the
    curve leaves the window (with some margin), the slope becomes undefined, or the
    solver stalls, e.g. at a singularity like x = 0 in y' = y/x. Returns (xs, ys) ordered by x."""
    g = slope_function(G)
    span = 3 * max(abs(y_range[0]), abs(y_range[1]), 1e-9)
    rhs = lambda s, u: [float(g(s, u[0]))]
    halves = []
    for end in (x_range[0], x_range[1]):
        xs, ys = [x0], [y0]
        if end != x0 and np.isfinite(rhs(x0, [y0])[0]):
            solver = RK45(rhs, x0, [y0], end, max_step=abs(end - x0) / 200)
            with np.errstate(all="ignore"):
                for _ in range(max_steps):
                    try:
                        if solver.step() is not None:    # the solver gave up (step too small)
                            break
                    except (ValueError, OverflowError, ZeroDivisionError):
                        break
                    u = solver.y[0]
                    if not np.isfinite(u) or abs(u) > span or (solver.step_size or 0) < 1e-9:
                        break
                    xs.append(solver.t)
                    ys.append(u)
                    if solver.status == "finished":
                        break
        halves.append((np.array(xs), np.array(ys)))
    (xl, yl), (xr, yr) = halves
    return np.concatenate([xl[::-1], xr[1:]]), np.concatenate([yl[::-1], yr[1:]])


def constants_of(general):
    return sorted(general.free_symbols & set(C), key=str)


def family_values(general, xs, vary=None, value=0.0, others=1.0):
    """y(xs) with the constant `vary` set to `value` and every other constant set to `others`.
    Complex or undefined values become NaN."""
    consts = constants_of(general)
    vary = vary if vary is not None else (consts[0] if consts else None)
    expr = general.subs({c: value if c == vary else others for c in consts})
    f = sp.lambdify(x, expr, "numpy")
    with np.errstate(all="ignore"):
        ys = np.broadcast_to(np.asarray(f(xs), dtype=complex), xs.shape)
    return np.where(np.abs(ys.imag) < 1e-9, ys.real, np.nan)


# ------------------------------------------------------------ matplotlib (CLI)

def slope_field(G, x_range=(-3, 3), y_range=(-3, 3), starts=None, n=21, save=None, show=True):
    X, YY, S = slope_grid(G, x_range, y_range, n)
    L = np.sqrt(1 + S**2)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.quiver(X, YY, 1 / L, S / L, angles="xy", color="0.6", width=0.003)

    if starts is None:
        starts = [(0.0, y0) for y0 in np.linspace(*y_range, 7)]

    for x0, y0 in starts:
        ax.plot(*integral_curve(G, x0, y0, x_range, y_range), lw=1.6)
        ax.plot(x0, y0, "ko", ms=3)

    ax.set(xlim=x_range, ylim=y_range, xlabel="x", ylabel="y", title=f"y' = {G.subs(Y, sp.Symbol('y'))}")
    ax.grid(alpha=0.3)
    return _finish(fig, save, show)


def solution_family(general, values=(-2, -1, -0.5, 0, 0.5, 1, 2), x_range=(-3, 3), save=None, show=True):
    consts = constants_of(general)
    xs = np.linspace(*x_range, 400)
    fig, ax = plt.subplots(figsize=(7, 5))
    for v in values:
        ax.plot(xs, family_values(general, xs, value=v), label=f"{consts[0]} = {v}" if consts else None)
    ax.set(xlabel="x", ylabel="y", title=f"y = {general}")
    if consts:
        ax.legend()
    ax.grid(alpha=0.3)
    return _finish(fig, save, show)


def _finish(fig, save, show=True):
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=120)
        plt.close()
    if show and not save:
        plt.show()
    return fig
