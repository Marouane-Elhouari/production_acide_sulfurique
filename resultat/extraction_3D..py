import numpy as np
import plotly.graph_objects as go

# ---------- 1. Data: {T: (binodale, tie_lines)} ----------
# colonnes: [solvant, soluté, diluant] -- données exemple, bddelhom b dyalk
binodal_25 = np.array([
    [0.05, 0.00, 0.95],
    [0.08, 0.10, 0.82],
    [0.15, 0.20, 0.65],
    [0.30, 0.25, 0.45],
    [0.50, 0.22, 0.28],
    [0.75, 0.12, 0.13],
    [0.92, 0.00, 0.08],
])
ties_25 = [
    ([0.08, 0.10, 0.82], [0.75, 0.12, 0.13]),
    ([0.15, 0.20, 0.65], [0.50, 0.22, 0.28]),
]

# T=40 fictive (zone hétérogène kat9ss) -- ghir bach nchoufo l-3D
def shrink(p, k=0.8):
    p = np.array(p, float)
    p[1] *= k                      # soluté n9ss
    p[0] += (1 - p.sum()) / 2      # n3awdo l-somme = 1
    p[2] += (1 - p.sum())
    return p

binodal_40 = np.array([shrink(p) for p in binodal_25])
ties_40 = [(shrink(a), shrink(b)) for a, b in ties_25]

data = {
    25: (binodal_25, ties_25),
    40: (binodal_40, ties_40),
}

# ---------- 2. Conversion ternaire -> cartésien ----------
def to_xy(p):
    p = np.atleast_2d(p)
    sol, solute, dil = p[:, 0], p[:, 1], p[:, 2]
    return sol + 0.5 * solute, (np.sqrt(3) / 2) * solute

fig = go.Figure()
Ts = sorted(data)
colors = ["royalblue", "darkorange", "green", "purple"]

# ---------- 3. Prisme: triangle + binodale + tie lines pour kol T ----------
for i, T in enumerate(Ts):
    binodal, ties = data[T]
    col = colors[i % len(colors)]

    # triangle
    tx = [0, 1, 0.5, 0]
    ty = [0, 0, np.sqrt(3) / 2, 0]
    fig.add_trace(go.Scatter3d(
        x=tx, y=ty, z=[T] * 4, mode="lines",
        line=dict(color="gray", width=3),
        showlegend=False, hoverinfo="skip"))

    # binodale
    x, y = to_xy(binodal)
    fig.add_trace(go.Scatter3d(
        x=x, y=y, z=[T] * len(x), mode="lines+markers",
        line=dict(color=col, width=6), marker=dict(size=3),
        name=f"Binodale {T}°C",
        customdata=binodal,
        hovertemplate="Solvant: %{customdata[0]:.3f}<br>"
                      "Soluté: %{customdata[1]:.3f}<br>"
                      "Diluant: %{customdata[2]:.3f}<br>"
                      f"T = {T}°C<extra></extra>"))

    # tie lines
    for j, (raf, ext) in enumerate(ties):
        pts = np.array([raf, ext])
        x, y = to_xy(pts)
        fig.add_trace(go.Scatter3d(
            x=x, y=y, z=[T, T], mode="lines+markers",
            line=dict(color=col, width=3, dash="dash"),
            marker=dict(size=4),
            name=f"Tie lines {T}°C", legendgroup=f"tie{T}",
            showlegend=(j == 0),
            customdata=pts,
            hovertemplate="Solvant: %{customdata[0]:.3f}<br>"
                          "Soluté: %{customdata[1]:.3f}<br>"
                          "Diluant: %{customdata[2]:.3f}<extra></extra>"))

# arêtes verticales dyal prisme
for vx, vy in [(0, 0), (1, 0), (0.5, np.sqrt(3) / 2)]:
    fig.add_trace(go.Scatter3d(
        x=[vx, vx], y=[vy, vy], z=[Ts[0], Ts[-1]], mode="lines",
        line=dict(color="gray", width=3),
        showlegend=False, hoverinfo="skip"))

# labels dyal sommets
fig.add_trace(go.Scatter3d(
    x=[0, 1, 0.5], y=[0, 0, np.sqrt(3) / 2], z=[Ts[0]] * 3,
    mode="text", text=["Diluant", "Solvant", "Soluté"],
    textfont=dict(size=14), showlegend=False, hoverinfo="skip"))

fig.update_layout(
    title="Prisme ternaire LLE (3D interactif)",
    scene=dict(
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        zaxis=dict(title="Température (°C)"),
        aspectmode="manual",
        aspectratio=dict(x=1, y=0.87, z=0.8),
    ),
    width=900, height=700,
)
fig.show()