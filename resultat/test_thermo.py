from thermo import Chemical
from thermo.unifac import UNIFAC

T = 351.15
xs = [0.4, 0.6]

Psat = [Chemical(n, T=T).Psat for n in ('ethanol', 'water')]
gam = UNIFAC.from_subgroups(T=T, xs=xs,
                            chemgroups=[{1: 1, 2: 1, 14: 1}, {16: 1}]).gammas()

P = sum(x * g * ps for x, g, ps in zip(xs, gam, Psat))
y = [x * g * ps / P for x, g, ps in zip(xs, gam, Psat)]

print(f"P bulle = {P/1e3:.2f} kPa")
print("y (vapeur) =", y)
print("P idéale (Raoult) =", sum(x*ps for x, ps in zip(xs, Psat))/1e3, "kPa")