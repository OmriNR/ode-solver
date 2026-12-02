import sympy as sp

x = sp.symbols('x')

def taylor_coeffs(f, x0, N):
    s = sp.series(sp.sympify(f).subs(x, x + x0), x, 0, N).removeO()
    return [sp.expand(s).coeff(x, k) for k in range(N)]

def power_series_solution(q1, q0, x0=0, N=8, b=0):
    """y'' + q1 y' + q0 y = b  with  y = Σ c_k (x-x0)^k.

    Comparing the coefficients of (x-x0)^k on both sides gives
        (k+2)(k+1) c_{k+2} + Σ_j [α_{k-j}(j+1)c_{j+1} + β_{k-j} c_j] = γ_k
    where α, β, γ are the Taylor coefficients of q1, q0, b.
    """
    alpha = taylor_coeffs(q1, x0, N)
    beta = taylor_coeffs(q0, x0, N)
    gamma = taylor_coeffs(b, x0, N)
    c0, c1 = sp.symbols("c0 c1")
    c = [c0, c1]
    for k in range(N - 2):
        s = sum(alpha[k - j] * (j + 1) * c[j + 1] + beta[k - j] * c[j] for j in range(k + 1))
        c.append(sp.expand((gamma[k] - s) / ((k + 2) * (k + 1))))
    X = x - x0
    y_series = sp.expand(sum(ck * X ** k for k, ck in enumerate(c)))
    y0 = y_series.coeff(c0)  # solution with c0=1, c1=0
    y1 = y_series.coeff(c1)  # solution with c0=0, c1=1
    return c, y0, y1

def legendre_series(alpha, N=10):
    def series_from(start):
        c = {start: sp.Integer(1)}
        for k in range(start, N - 2, 2):
            c[k + 2] = sp.Rational(1) * (k - alpha) * (k + alpha + 1) / ((k + 1) * (k + 2)) * c[k]
        return sum(ck * x**k for k, ck in c.items())
    return series_from(0), series_from(1)
