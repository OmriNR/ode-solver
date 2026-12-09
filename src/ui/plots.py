"""Interactive Plotly versions of the slope field and the family of solutions."""

import numpy as np
import plotly.graph_objects as go

from assistant.plots import constants_of, family_values, integral_curve, slope_grid

_LAYOUT = dict(
    height=560,
    margin=dict(l=20, r=20, t=30, b=20),
    legend=dict(orientation="h", y=-0.15),
    hovermode="closest",
)


def slope_field_figure(G, x_range, y_range, starts, ivp=None, n=21):
    """Short segments of slope G(x, y) on a grid, integral curves through `starts`,
    and the curve through `ivp` = (x0, y0) drawn thicker."""
    X, YY, S = slope_grid(G, x_range, y_range, n)
    # segment of fixed length in screen-ish units: scale x and y by the window size
    dx_cell = (x_range[1] - x_range[0]) / (n - 1)
    dy_cell = (y_range[1] - y_range[0]) / (n - 1)
    ratio = dy_cell / dx_cell
    L = np.sqrt(1 + (S / ratio) ** 2)
    hx = 0.35 * dx_cell / L
    hy = hx * S
    seg_x = np.stack([X - hx, X + hx, np.full_like(X, np.nan)], axis=-1).ravel()
    seg_y = np.stack([YY - hy, YY + hy, np.full_like(X, np.nan)], axis=-1).ravel()

    fig = go.Figure(go.Scatter(x=seg_x, y=seg_y, mode="lines", line=dict(color="rgba(120,120,120,0.6)", width=1.2),
                               hoverinfo="skip", name="שדה כיוונים"))
    for x0, y0 in starts:
        xs, ys = integral_curve(G, x0, y0, x_range, y_range)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(width=1.8), showlegend=False,
                                 hovertemplate="x = %{x:.3f}<br>y = %{y:.3f}<extra></extra>"))
    if starts:
        fig.add_trace(go.Scatter(x=[p[0] for p in starts], y=[p[1] for p in starts], mode="markers",
                                 marker=dict(color="black", size=5), name="נקודות התחלה", hoverinfo="skip"))
    if ivp is not None:
        xs, ys = integral_curve(G, ivp[0], ivp[1], x_range, y_range)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="crimson", width=4),
                                 name=f"y({ivp[0]:g}) = {ivp[1]:g}",
                                 hovertemplate="x = %{x:.3f}<br>y = %{y:.3f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[ivp[0]], y=[ivp[1]], mode="markers", showlegend=False,
                                 marker=dict(color="crimson", size=10), hoverinfo="skip"))
    fig.update_layout(**_LAYOUT,
                      xaxis=dict(title="x", range=list(x_range), zeroline=True),
                      yaxis=dict(title="y", range=list(y_range), zeroline=True))
    return fig


def family_figure(general, x_range, vary, values, others=1.0):
    """Curves y(x) for several values of the constant `vary`, the other constants fixed."""
    xs = np.linspace(*x_range, 500)
    fig = go.Figure()
    all_ys = []
    for v in values:
        ys = family_values(general, xs, vary=vary, value=v, others=others)
        all_ys.append(ys)
        name = f"{vary} = {v:g}" if vary is not None else "y"
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=name,
                                 hovertemplate=name + "<br>x = %{x:.3f}<br>y = %{y:.3f}<extra></extra>"))
        if vary is None:
            break
    layout = dict(_LAYOUT, xaxis=dict(title="x", range=list(x_range), zeroline=True), yaxis=dict(title="y"))
    finite = np.concatenate(all_ys)
    finite = finite[np.isfinite(finite)]
    if finite.size:   # ignore blow-ups (e.g. tan near its poles) when choosing the y range
        lo, hi = np.percentile(finite, [3, 97])
        pad = 0.15 * (hi - lo) or 1.0
        layout["yaxis"] = dict(title="y", range=[lo - pad, hi + pad], zeroline=True)
    fig.update_layout(**layout)
    return fig


__all__ = ["constants_of", "family_figure", "slope_field_figure"]
