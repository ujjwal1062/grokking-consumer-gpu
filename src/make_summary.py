import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "logs"

WIDTHS = {64, 128, 256}
WDS = {0.0, 0.3, 1.0}
FRACS = {0.3, 0.5}
SEEDS = {0, 1, 2}


def canonical_name(frac, seed, width, wd):
    return f"frac{float(frac)}_seed{int(seed)}_d{int(width)}_wd{float(wd)}"


def expected_phase5_configs():
    return {
        canonical_name(frac, seed, width, wd)
        for wd in WDS for frac in FRACS for width in WIDTHS for seed in SEEDS
    }


def main():
    by_key = {}
    for meta_path in sorted(LOGS.glob("*_meta.json")):
        try:
            with open(meta_path) as f:
                m = json.load(f)
        except Exception:
            continue
        a = m.get("args", {})
        frac = a.get("train_frac")
        seed = a.get("seed")
        width = a.get("d_model")
        layers = a.get("n_layers", 2)
        wd = a.get("wd")
        if None in (frac, seed, width, wd):
            continue

        frac_f = round(float(frac), 3)
        wd_f = round(float(wd), 3)
        width_i = int(width)
        seed_i = int(seed)
        layers_i = int(layers)

        if frac_f not in FRACS or wd_f not in WDS:
            continue
        if width_i not in WIDTHS or seed_i not in SEEDS or layers_i != 2:
            continue

        key = (frac_f, seed_i, width_i, layers_i, wd_f)
        canon = canonical_name(frac_f, seed_i, width_i, wd_f)
        is_canonical = (meta_path.stem == f"{canon}_meta")

        if key not in by_key or is_canonical:
            by_key[key] = (canon, meta_path, m)

    rows = []
    seen_names = set()
    for key in sorted(by_key.keys()):
        canon, meta_path, m = by_key[key]
        seen_names.add(canon)
        a = m.get("args", {})
        max_steps = a.get("max_steps")
        rows.append({
            "run_name": canon,
            "train_frac": a.get("train_frac"),
            "seed": a.get("seed"),
            "d_model": a.get("d_model"),
            "n_layers": a.get("n_layers"),
            "wd": a.get("wd"),
            "max_steps": max_steps,
            "M": m.get("M"),
            "G": m.get("G") if m.get("G") is not None else f">{max_steps} (censored)",
            "gap": m.get("gap"),
            "censored": m.get("censored"),
            "wall_time_s": round(m["wall_time_s"], 1) if m.get("wall_time_s") else None,
            "peak_alloc_MB": round(m["peak_allocated_MB"], 1) if m.get("peak_allocated_MB") else None,
            "peak_reserved_MB": round(m["peak_reserved_MB"], 1) if m.get("peak_reserved_MB") else None,
            "idle_power_W": m.get("idle_power_W"),
            "mean_power_W": m.get("mean_power_W"),
            "mean_temp_C": m.get("mean_temp_C"),
            "max_temp_C": m.get("max_temp_C"),
            "mean_clock_MHz": m.get("mean_clock_MHz"),
            "energy_J_gross": m.get("energy_J_gross"),
            "energy_J_net": m.get("energy_J_net"),
        })

    out = LOGS / "summary_table.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out} with {len(rows)} Phase 5 runs")

    expected = expected_phase5_configs()
    missing = sorted(expected - seen_names)
    print(f"expected: {len(expected)} | present: {len(expected & seen_names)} | missing: {len(missing)}")
    if missing:
        print("Missing configs:")
        for x in missing:
            print(" ", x)


if __name__ == "__main__":
    main()