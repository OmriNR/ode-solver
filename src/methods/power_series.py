import sympy as sp

x = sp.symbols('x')

def taylor_coeffs(f, x0, N):
    s = sp.series(sp.sympify(f).subs(x, x + x0), x, 0, N).removeO()
    return [sp.expand(s).coeff(x, k) for k in range(N)]

def power_series_solution(q1, q0, x0=0, N=8):
    alpha = taylor_coeffs(q1, x0, N)
    beta = taylor_coeffs(q0, x0, N)
    c0, c1 = sp.symbols("c0 c1")
    c = [c0, c1]
    for k in range(N - 2):
        s = sum(alpha[k - j] * (j + 1) * c[j + 1] + beta[k - j] * c[j] for j in range(k + 1))
        c.append(sp.expand(-s / ((k + 2) * (k + 1))))
    X = x - x0
    y_series = sum(ck * X ** k for k, ck in enumerate(c))
    y0 = sp.expand(y_series).coeff(c0)  # solution with c0=1, c1=0
    y1 = sp.expand(y_series).coeff(c1)  # solution with c0=0, c1=1
    return c, y0, y1

def legendre_series(alpha, N=10):
    def series_from(start):
        c = {start: sp.Integer(1)}
        for k in range(start, N - 2, 2):
            c[k + 2] = sp.Rational(1) * (k - alpha) * (k + alpha + 1) / ((k + 1) * (k + 2)) * c[k]
        return sum(ck * x**k for k, ck in c.items())
    return series_from(0), series_from(1)