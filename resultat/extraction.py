import numpy as np
import plotly.graph_objects as go

binodal = np.array([
    [0.0915, 0.0000, 0.9085],
    [0.2122, 0.1178, 0.6700],
    [0.2992, 0.1789, 0.5219],
    [0.4324, 0.2302, 0.3374],
    [0.5270, 0.2387, 0.2343],
    [0.5911, 0.2316, 0.1773],
    [0.6642, 0.2112, 0.1246],
    [0.7532, 0.1807, 0.0661],
    [0.8231, 0.1463, 0.0306],
    [0.8789, 0.1067, 0.0144],
    [0.9094, 0.0811, 0.0095],
    [0.9378, 0.0554, 0.0068],
    [0.9661, 0.0285, 0.0054],
    [0.9953, 0.0000, 0.0047],
])
tie_lines = [
  ([0.9788, 0.0192, 0.0020], [0.1455, 0.0586, 0.7959]),  # T1 : (aqueuse, organique)
     ([0.9580, 0.0382, 0.0038], [0.2092, 0.1153, 0.6755]),  # T2
     ([0.9344, 0.0588, 0.0068], [0.2747, 0.1620, 0.5633]),  # T3
     ([0.9083, 0.0804, 0.0113], [0.3423, 0.1984, 0.4593]), 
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
        hovertemplate="acide acetique : %{a:.3f}<br>eau: %{b:.3f}<br>Solvant: %{c:.3f}<extra></extra>",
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