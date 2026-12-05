import os, sys, csv, math, time, argparse
import numpy as np
from tqdm import tqdm
from scipy.stats import qmc
import clr

DWSIM_PATH = r"C:\Users\pc\AppData\Local\DWSIM"
FLOWSHEET = r"C:\Users\pc\Desktop\production de l'acide sulfurique\production_de_acide_sulfirique_version_complet.dwxmz"
OUTPUT_CSV = r"C:\Users\pc\Desktop\production de l'acide sulfurique\data_final.csv"
N_SAMPLES = 4500

sys.path.append(DWSIM_PATH)
os.chdir(DWSIM_PATH)
for dll in ["CapeOpen.dll", "DWSIM.Automation.dll", "DWSIM.Interfaces.dll",
            "DWSIM.GlobalSettings.dll", "DWSIM.SharedClasses.dll",
            "DWSIM.Thermodynamics.dll", "DWSIM.UnitOperations.dll",
            "DWSIM.Inspector.dll", "System.Buffers.dll"]:
    clr.AddReference(os.path.join(DWSIM_PATH, dll))
from DWSIM.Automation import Automation3

INPUT_TAGS = {
    "so2": "G-01",
    "air": "A-01",
    "comp": "C-1",
    "E01": "E-01",
    "E02": "E-02",
    "E03": "E-03",
    "E05": "E-05",
    "water": "W-02",
    "water3": "W-03",
    "hyd": "RCONV-4",
    "hyd2": "RCONV-6",
}
OUT_ACID = "ACID-FIN"
OUT_STACK = "G-14"
BED_OUTS = ["G-04", "G-06", "G-08", "G-12"]
DUTY_BLOCKS = ["E-01", "E-02", "E-03", "E-04", "E-05", "CL-4"]
COMP_BLOCK = "C-1"

BOUNDS = {
    "so2_flow": (80, 120),
    "air_flow": (700, 950),
    "air_humid": (0.0, 0.04),
    "air_T": (5, 40),
    "comp_P": (1.2, 1.6),
    "comp_eff": (65, 85),
    "T_E01": (400, 450),
    "T_E02": (410, 450),
    "T_E03": (410, 450),
    "T_E05": (400, 440),
    "water_flow": (95, 115),
    "water3_flow": (3, 8),
    "T_hyd": (60, 100),
}
FEATURES = list(BOUNDS.keys())
BASE = {"so2_flow": 100, "air_flow": 809, "air_humid": 0.025, "air_T": 25,
        "comp_P": 1.3, "comp_eff": 75, "T_E01": 420, "T_E02": 430,
        "T_E03": 430, "T_E05": 420, "water_flow": 102, "water3_flow": 5.6,
        "T_hyd": 80}

COMPOUNDS = ["Sulfur dioxide", "Oxygen", "Nitrogen", "Argon", "Carbon dioxide",
             "Sulfur trioxide", "Water", "Sulfuric acid"]
MW = {"Sulfur dioxide": 64.064, "Oxygen": 31.999, "Nitrogen": 28.013,
      "Argon": 39.948, "Carbon dioxide": 44.01, "Sulfur trioxide": 80.063,
      "Water": 18.015, "Sulfuric acid": 98.079}


def C2K(c):
    return c + 273.15


def K2C(k):
    return k - 273.15


def bar2pa(p):
    return p * 1e5


def kmolh2mols(v):
    return v * 1000.0 / 3600.0


def mols2kmolh(v):
    return v * 3600.0 / 1000.0


def obj(sim, tag):
    o = sim.GetFlowsheetSimulationObject(tag)
    if o is None:
        raise RuntimeError(f"Objet '{tag}' introuvable")
    impl = getattr(o, "__implementation__", None)
    if impl is not None:
        return impl
    return o

def list_tags(sim):
    out = []
    try:
        for o in sim.SimulationObjects.Values:
            out.append(str(o.GraphicObject.Tag))
    except Exception as e:
        print("list_tags:", e)
    return sorted(out)


def try_set(o, names, value):
    for n in names:
        try:
            setattr(o, n, value)
            return True
        except Exception:
            continue
    raise AttributeError(f"Aucune propriete parmi {names} sur {o}")


def set_stream(tag, sim, T_C=None, P_bar=None, molar_kmolh=None, comp=None):
    s = obj(sim, tag)
    ph = s.Phases[0]
    if T_C is not None:
        ph.Properties.temperature = C2K(T_C)
    if P_bar is not None:
        ph.Properties.pressure = bar2pa(P_bar)
    if molar_kmolh is not None:
        ph.Properties.molarflow = kmolh2mols(molar_kmolh)
    if comp is not None:
        for name in COMPOUNDS:
            ph.Compounds[name].MoleFraction = float(comp.get(name, 0.0))


def set_inputs(sim, x):
    set_stream(INPUT_TAGS["so2"], sim, molar_kmolh=x["so2_flow"])
    h = x["air_humid"]
    set_stream(INPUT_TAGS["air"], sim, T_C=x["air_T"], molar_kmolh=x["air_flow"],
               comp={"Oxygen": 0.21 * (1 - h), "Nitrogen": 0.79 * (1 - h), "Water": h})
    comp = obj(sim, INPUT_TAGS["comp"])
    try_set(comp, ["POut"], bar2pa(x["comp_P"]))

    try_set(comp, ["AdiabaticEfficiency", "EficienciaAdiabatica", "Eficiencia"], x["comp_eff"])
    for key, name in [("E01", "T_E01"), ("E02", "T_E02"), ("E03", "T_E03"), ("E05", "T_E05")]:
        try_set(obj(sim, INPUT_TAGS[key]), ["OutletTemperature"], C2K(x[name]))
    set_stream(INPUT_TAGS["water"], sim, molar_kmolh=x["water_flow"])
    if INPUT_TAGS.get("water3"):
        set_stream(INPUT_TAGS["water3"], sim, molar_kmolh=x["water3_flow"])
    try_set(obj(sim, INPUT_TAGS["hyd"]), ["OutletTemperature"], C2K(x["T_hyd"]))
    try_set(obj(sim, INPUT_TAGS["hyd2"]), ["OutletTemperature"], C2K(x["T_hyd"]))

def solve(interf, sim):
    errs = interf.CalculateFlowsheet2(sim)
    if errs is None:
        return []
    return [str(e) for e in errs]


def f(v):
    try:
        return float(v)
    except Exception:
        return math.nan


def read_T(sim, tag):
    return K2C(f(obj(sim, tag).Phases[0].Properties.temperature))


def read_molar(sim, tag):
    return mols2kmolh(f(obj(sim, tag).Phases[0].Properties.molarflow))


def read_x(sim, tag):
    ph = obj(sim, tag).Phases[0]
    return {c: f(ph.Compounds[c].MoleFraction) for c in COMPOUNDS}


def read_duty(sim, tag):
    o = obj(sim, tag)
    for n in ["DeltaQ", "EnergyFlow"]:
        try:
            v = f(getattr(o, n))
            if not math.isnan(v):
                return v
        except Exception:
            pass
    return math.nan


def mass_fraction(x, comp):
    tot = sum(x[c] * MW[c] for c in COMPOUNDS)
    return x[comp] * MW[comp] / tot if tot > 0 else math.nan


def read_output(sim, x):
    out = {}
    xa = read_x(sim, OUT_ACID)
    flow_acid = read_molar(sim, OUT_ACID)
    out["acid_wt_H2SO4"] = 100 * mass_fraction(xa, "Sulfuric acid")
    out["acid_flow_kmolh"] = flow_acid
    out["acid_H2SO4_kmolh"] = flow_acid * xa["Sulfuric acid"]
    xs = read_x(sim, OUT_STACK)
    flow_stack = read_molar(sim, OUT_STACK)
    out["stack_flow_kmolh"] = flow_stack
    out["stack_SO2_kmolh"] = flow_stack * xs["Sulfur dioxide"]
    out["stack_SO2_ppm"] = 1e6 * xs["Sulfur dioxide"]
    out["conv_global_pct"] = 100 * (1 - out["stack_SO2_kmolh"] / x["so2_flow"])
    for tag in BED_OUTS:
        out[f"T_{tag}"] = read_T(sim, tag)
    out["duty_exchangers_kW"] = sum(read_duty(sim, t) for t in DUTY_BLOCKS)
    out["compressor_kW"] = read_duty(sim, COMP_BLOCK)
    out["T_acid_fin"] = read_T(sim, OUT_ACID)
    for t in DUTY_BLOCKS + ["RCONV-4", "RCONV-6"]:
        out[f"Q_{t}"] = read_duty(sim, t)
    return out


def check_output(out):
    for k, v in out.items():
        if math.isnan(v) or math.isinf(v):
            return f"nan_{k}"
    if not (0 < out["acid_wt_H2SO4"] <= 100):
        return "acid_wt_hors_plage"
    if out["acid_flow_kmolh"] <= 0:
        return "pas_d_acide"
    return None


def attempt(interf, sim, x):
    try:
        set_inputs(sim, x)
        errs = solve(interf, sim)
        if errs:
            return "error", "solve_error: " + errs[0][:80]
        out = read_output(sim, x)
        reason = check_output(out)
        if reason:
            return "error", reason
        return "ok", out
    except Exception as e:
        return "error", f"exception: {str(e)[:80]}"


def make_samples(n):
    lows = [BOUNDS[k][0] for k in FEATURES]
    highs = [BOUNDS[k][1] for k in FEATURES]
    unit = qmc.LatinHypercube(d=len(FEATURES), seed=42).random(n=n)
    arr = qmc.scale(unit, lows, highs)
    return [dict(zip(FEATURES, row)) for row in arr]


def preflight(interf, sim):
    print("Tags trouves :", list_tags(sim))
    st, base_out = attempt(interf, sim, BASE)
    if st != "ok":
        raise SystemExit(f"Cas de base non converge : {base_out}")
    print("--- Cas de base ---")
    for k, v in base_out.items():
        print(f"  {k:22s} = {v:12.4f}")
    print("--- Sondes ---")
    for k in FEATURES:
        x = dict(BASE)
        lo, hi = BOUNDS[k]
        x[k] = hi if BASE[k] != hi else lo
        st, out = attempt(interf, sim, x)
        if st != "ok":
            print(f"  {k:12s} -> ECHEC ({out})")
            continue
        diffs = [o for o in out if abs(out[o] - base_out[o]) > 1e-6 * max(1, abs(base_out[o]))]
        print(f"  {k:12s} -> {'OK' if diffs else 'AUCUN EFFET'}  {diffs[:3]}")
    attempt(interf, sim, BASE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--n", type=int, default=N_SAMPLES) # modifier le nb de data collecté sans le modifier dans le code
    args = ap.parse_args()

    interf = Automation3()
    sim = interf.LoadFlowsheet(FLOWSHEET)
 
    if args.list:
        print(list_tags(sim))
        return
    if args.test:
        preflight(interf, sim)
        return

    samples = make_samples(args.n)
    done = 0
    if os.path.exists(OUTPUT_CSV):
        with open(OUTPUT_CSV, newline="") as fh:
            done = max(0, sum(1 for _ in fh) - 1)
        print(f"Reprise a l'echantillon {done}")

    ok = fail = 0
    reasons = {}
    t0 = time.time()
    with open(OUTPUT_CSV, "a", newline="") as fh:
        writer = None
        for i in tqdm(range(done, len(samples))):
            x = samples[i]
            st, res = attempt(interf, sim, x)
            if st != "ok":
                fail += 1
                reasons[res] = reasons.get(res, 0) + 1
                attempt(interf, sim, BASE)
                continue
            row = {"sample_id": i, **x, **res}
            if writer is None:
                writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
                if os.path.getsize(OUTPUT_CSV) == 0:
                    writer.writeheader()
            writer.writerow(row)
            fh.flush()
            ok += 1
    print(f"Termine : {ok} OK, {fail} echecs en {time.time() - t0:.0f}s")
    for r, c in sorted(reasons.items(), key=lambda kv: -kv[1])[:10]:
        print(f"  {c:5d} x {r}")


if __name__ == "__main__":
    main()