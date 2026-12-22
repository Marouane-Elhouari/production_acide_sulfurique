import numpy as np
import matplotlib.pyplot as plt
import mpltern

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
    ([0.9083, 0.0804, 0.0113], [0.3423, 0.1984, 0.4593]),  # T4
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