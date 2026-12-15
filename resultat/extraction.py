import numpy as np
import plotly.graph_objects as go

binodal = np.array([
    [0.05, 0.00, 0.95],
    [0.08, 0.10, 0.82],
    [0.15, 0.20, 0.65],
    [0.30, 0.25, 0.45],
    [0.50, 0.22, 0.28],
    [0.75, 0.12, 0.13],
    [0.92, 0.00, 0.08],
])
tie_lines = [
    ([0.08, 0.10, 0.82], [0.75, 0.12, 0.13]),
    ([0.15, 0.20, 0.65], [0.50, 0.22, 0.28]),
]

fig = go.Figure()


fig.add_trace(go.Scatterternary(
    a=binodal[:, 1], b=binodal[:, 2], c=binodal[:, 0],
    mode="lines+markers", name="Binodale",
    line=dict(color="blue"), marker=dict(size=5),
))



for i, (raf, ext) in enumerate(tie_lines):
    fig.add_trace(go.Scatterternary(
        a=[raf[1], ext[1]], b=[raf[2], ext[2]], c=[raf[0], ext[0]],
        mode="lines+markers", name="Tie lines",
        legendgroup="tie", showlegend=(i == 0),
        line=dict(color="red", dash="dash"), marker=dict(size=6),
        hovertemplate="Soluté: %{a:.3f}<br>Diluant: %{b:.3f}<br>Solvant: %{c:.3f}<extra></extra>",
    ))

fig.update_layout(
    ternary=dict(
        sum=1,
        aaxis=dict(title="Soluté", min=0, linewidth=2, ticks="outside"),
        baxis=dict(title="Diluant", min=0, linewidth=2, ticks="outside"),
        caxis=dict(title="Solvant", min=0, linewidth=2, ticks="outside"),
    ),
    title="Diagramme ternaire LLE",
    width=700, height=600,
)
fig.show()