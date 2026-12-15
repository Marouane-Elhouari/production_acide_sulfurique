import numpy as np
import matplotlib.pyplot as plt
import mpltern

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

fig = plt.figure()
ax = fig.add_subplot(projection="ternary")
ax.plot(binodal[:, 0], binodal[:, 1], binodal[:, 2], "b-", label="Binodale")
for a, b in tie_lines:
    ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], "r--o", ms=3)
ax.set_tlabel("Solvant")
ax.set_llabel("Soluté")
ax.set_rlabel("Diluant")
ax.legend()
plt.show()