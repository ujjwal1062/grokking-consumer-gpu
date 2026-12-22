import csv
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "logs"
REPORT = ROOT / "report"

WIDTHS = [64, 128, 256]
WDS = [0.0, 0.3, 1.0]
FRACS = [0.3, 0.5]
SEEDS = [0, 1, 2]


def load_phase5():
    by_key = {}
    for p in sorted(LOGS.glob("*_meta.json")):
        with open(p) as f:
            m = json.load(f)
        a = m.get("args", {})
        if a.get("train_frac") is None:
            continue
        frac = round(float(a["train_frac"]), 3)
        wd = round(float(a["wd"]), 3)
        width = int(a["d_model"])
        seed = int(a["seed"])
        if frac not in FRACS or wd not in WDS or width not in WIDTHS or seed not in SEEDS:
            continue
        key = (frac, wd, width, seed)
        canon = f"frac{float(frac)}_seed{seed}_d{width}_wd{float(wd)}_meta"
        if key not in by_key or p.stem == canon:
            by_key[key] = m
    return list(by_key.values())


def main():
    metas = load_phase5()
    rows = []
    for m in metas:
        a = m["args"]
        G = m.get("G")
        max_steps = a["max_steps"]
        wall = m.get("wall_time_s")
        mean_p = m.get("mean_power_W")
        idle_p = m.get("idle_power_W")
        if G is None or wall is None or max_steps is None:
            continue
        sec_per_step = wall / max_steps
        time_to_G = G * sec_per_step
        e_gross_to_G_kJ = (time_to_G * mean_p / 1000.0) if mean_p is not None else None
        e_net_to_G_kJ = (
            time_to_G * (mean_p - idle_p) / 1000.0
            if (mean_p is not None and idle_p is not None)
            else None
        )
        rows.append({
            "frac": float(a["train_frac"]),
            "wd": float(a["wd"]),
            "width": int(a["d_model"]),
            "seed": int(a["seed"]),
            "G": G,
            "time_to_G_s": round(time_to_G, 1),
            "energy_gross_to_G_kJ": round(e_gross_to_G_kJ, 2) if e_gross_to_G_kJ else None,
            "energy_net_to_G_kJ": round(e_net_to_G_kJ, 2) if e_net_to_G_kJ else None,
        })

    out_csv = REPORT / "cost_to_g_table.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out_csv} ({len(rows)} non-censored runs)")

    print("\nMedian cost to generalise G (sec / gross kJ):")
    for frac in FRACS:
        for wd in [0.3, 1.0]:
            for width in WIDTHS:
                sub = [r for r in rows if r["frac"] == frac and r["wd"] == wd and r["width"] == width]
                if sub:
                    print(
                        f"frac={frac:.1f} wd={wd:.1f} d={width:3d} | "
                        f"median G={median([r['G'] for r in sub]):6.0f} | "
                        f"time={median([r['time_to_G_s'] for r in sub]):5.1f}s | "
                        f"E_gross={median([r['energy_gross_to_G_kJ'] for r in sub]):5.2f} kJ"
                    )


if __name__ == "__main__":
    main()