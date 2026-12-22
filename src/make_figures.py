import csv
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "logs"
FIGS = ROOT / "figures"
REPORT = ROOT / "report"
FIGS.mkdir(exist_ok=True)
REPORT.mkdir(exist_ok=True)

MAX_STEPS = 30000
WIDTHS = [64, 128, 256]
WDS = [0.0, 0.3, 1.0]
FRACS = [0.3, 0.5]
SEEDS = [0, 1, 2]


def canonical_name(frac, seed, width, wd):
    return f"frac{float(frac)}_seed{int(seed)}_d{int(width)}_wd{float(wd)}"


def load_phase5_metas():
    by_key = {}
    for p in sorted(LOGS.glob("*_meta.json")):
        try:
            with open(p) as f:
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
        is_canonical = (p.stem == f"{canon}_meta")

        if key not in by_key or is_canonical:
            m["_source_meta"] = p.name
            m["_key"] = key
            by_key[key] = m

    return sorted(by_key.values(), key=lambda m: m["_key"])


def energy_fields(m):
    wall = m.get("wall_time_s") or 0.0
    mean_p = m.get("mean_power_W")
    idle_p = m.get("idle_power_W")
    e_gross_j = m.get("energy_J_gross")
    e_net_j = m.get("energy_J_net")
    if e_gross_j is None and mean_p is not None:
        e_gross_j = mean_p * wall
    if e_net_j is None and mean_p is not None and idle_p is not None:
        e_net_j = (mean_p - idle_p) * wall
    return (
        e_gross_j / 1000.0 if e_gross_j is not None else None,
        e_net_j / 1000.0 if e_net_j is not None else None,
        mean_p,
        idle_p,
    )


def fig1_representative():
    candidates = [
        LOGS / "frac0.3_seed0_d128_wd1.0.csv",
        LOGS / "pilot_frac03_wd1.csv",
    ]
    csv_path = next((p for p in candidates if p.exists()), None)
    if csv_path is None:
        print("WARN: representative CSV not found; skipping Fig 1")
        return

    steps, tr_acc, va_acc = [], [], []
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            steps.append(int(r["step"]))
            tr_acc.append(float(r["train_acc"]))
            va_acc.append(float(r["val_acc"]))

    meta_candidates = [
        LOGS / "frac0.3_seed0_d128_wd1.0_meta.json",
        LOGS / "pilot_frac03_wd1_meta.json",
    ]
    meta_path = next((p for p in meta_candidates if p.exists()), None)
    M = G = None
    if meta_path is not None:
        with open(meta_path) as f:
            m = json.load(f)
        M, G = m.get("M"), m.get("G")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = [s if s > 0 else 0.5 for s in steps]
    ax.plot(x, tr_acc, label="train accuracy", linewidth=1.8)
    ax.plot(x, va_acc, label="validation accuracy", linewidth=1.8)
    ax.set_xscale("log")
    ax.set_xlabel("Training step (log scale)")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(-0.02, 1.05)
    ax.axhline(0.99, color="gray", linestyle="--", linewidth=0.8)
    if M is not None:
        ax.axvline(max(M, 0.5), color="tab:blue", linestyle=":", linewidth=1.0)
        ax.text(max(M, 0.5) * 1.08, 0.06, f"M={M}", fontsize=8, color="tab:blue")
    if G is not None:
        ax.axvline(G, color="tab:orange", linestyle=":", linewidth=1.0)
        ax.text(G * 0.72, 0.06, f"G={G}", fontsize=8, color="tab:orange")
    ax.set_title("Representative grokking run (frac 0.3, seed 0, width 128, wd 1.0)")
    ax.legend(loc="lower right")
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    out = FIGS / "fig1_representative_grokking.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"wrote {out}")


def fig2_G_vs_wd(metas):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    markers = {64: "o", 128: "s", 256: "^"}
    colors = {64: "tab:blue", 128: "tab:green", 256: "tab:red"}

    for ax, frac in zip(axes, FRACS):
        subset = [m for m in metas if abs(float(m["args"]["train_frac"]) - frac) < 1e-6]
        for width in WIDTHS:
            for wd in WDS:
                pts = [
                    m for m in subset
                    if int(m["args"]["d_model"]) == width
                    and abs(float(m["args"]["wd"]) - wd) < 1e-6
                ]
                xs_seed = [wd + (int(m["args"]["seed"]) - 1) * 0.025 for m in pts]
                for xpt, m in zip(xs_seed, pts):
                    if m.get("G") is not None:
                        ax.scatter(
                            xpt, m["G"], marker=markers[width], s=28,
                            color=colors[width], alpha=0.65, zorder=3
                        )
                    else:
                        ax.scatter(
                            xpt, MAX_STEPS * 1.02, marker=markers[width], s=36,
                            facecolors="none", edgecolors=colors[width], alpha=0.8, zorder=3
                        )

            med_x, med_y = [], []
            for wd in WDS:
                vals = [
                    m["G"] for m in subset
                    if int(m["args"]["d_model"]) == width
                    and abs(float(m["args"]["wd"]) - wd) < 1e-6
                    and m.get("G") is not None
                ]
                if vals:
                    med_x.append(wd)
                    med_y.append(median(vals))
            if med_x:
                ax.plot(
                    med_x, med_y, marker=markers[width], color=colors[width],
                    linewidth=1.8, label=f"width {width} (median)"
                )

        ax.axhline(MAX_STEPS, color="gray", linestyle="--", linewidth=0.9)
        ax.text(0.02, MAX_STEPS * 1.04, "censored (> budget)", fontsize=8, color="gray")
        ax.set_yscale("log")
        ax.set_ylim(700, MAX_STEPS * 1.35)
        ax.set_xticks(WDS)
        ax.set_xlabel("Weight decay")
        ax.set_title(f"Training fraction = {frac}")
        ax.grid(True, which="both", alpha=0.25)

    axes[0].set_ylabel("Steps to generalise G (log scale)")
    handles, labels = axes[1].get_legend_handles_labels()
    if handles:
        axes[1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    out = FIGS / "fig2_G_vs_weight_decay.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"wrote {out}")


def fig3_gap_vs_width(metas):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    colors = {0.3: "tab:purple", 1.0: "tab:orange"}
    markers = {0.3: "o", 1.0: "s"}
    xpos = {64: 0, 128: 1, 256: 2}

    for ax, frac in zip(axes, FRACS):
        subset = [m for m in metas if abs(float(m["args"]["train_frac"]) - frac) < 1e-6]
        for wd in [0.3, 1.0]:
            for width in WIDTHS:
                pts = [
                    m for m in subset
                    if int(m["args"]["d_model"]) == width
                    and abs(float(m["args"]["wd"]) - wd) < 1e-6
                    and m.get("gap") is not None
                ]
                xs = [xpos[width] + (int(m["args"]["seed"]) - 1) * 0.06 for m in pts]
                for xpt, m in zip(xs, pts):
                    ax.scatter(
                        xpt, m["gap"], color=colors[wd], marker=markers[wd],
                        s=26, alpha=0.6
                    )
            med_x, med_y = [], []
            for width in WIDTHS:
                gaps = [
                    m["gap"] for m in subset
                    if int(m["args"]["d_model"]) == width
                    and abs(float(m["args"]["wd"]) - wd) < 1e-6
                    and m.get("gap") is not None
                ]
                if gaps:
                    med_x.append(xpos[width])
                    med_y.append(median(gaps))
            if med_x:
                ax.plot(
                    med_x, med_y, color=colors[wd], marker=markers[wd],
                    linewidth=1.8, label=f"wd={wd} (median)"
                )

        ax.set_xticks([xpos[w] for w in WIDTHS])
        ax.set_xticklabels([str(w) for w in WIDTHS])
        ax.set_xlim(-0.35, 2.35)
        ax.set_xlabel("Model width (d_model)")
        ax.set_title(f"Training fraction = {frac}")
        ax.grid(True, which="both", alpha=0.25)

    axes[0].set_ylabel("Grokking gap G - M (steps)")
    axes[1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    out = FIGS / "fig3_gap_vs_width.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"wrote {out}")


def fig4_vram_vs_params():
    csv_path = LOGS / "stress_benchmark.csv"
    if not csv_path.exists():
        print("WARN: logs/stress_benchmark.csv not found; run stress_benchmark.py first")
        return

    rows = []
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            if r.get("params") in (None, "", "None"):
                continue
            rows.append({
                "d_model": int(r["d_model"]),
                "n_layers": int(r["n_layers"]),
                "params_m": float(r["params"]) / 1e6,
                "theory_mb": float(r["theory_mb"]),
                "peak_alloc_mb": float(r["peak_alloc_mb"]),
                "peak_res_mb": float(r["peak_res_mb"]),
                "exceeds_6gb": str(r.get("exceeds_6gb", "")).lower() == "true",
            })
    if not rows:
        return

    rows.sort(key=lambda r: r["params_m"])
    params = [r["params_m"] for r in rows]
    theory = [r["theory_mb"] for r in rows]
    alloc = [r["peak_alloc_mb"] for r in rows]
    res = [r["peak_res_mb"] for r in rows]

    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    ax.plot(params, theory, "--", color="gray", linewidth=1.5, label="theory 16 B/param")
    ax.plot(params, alloc, "o-", color="tab:blue", label="measured peak allocated")
    ax.plot(params, res, "s-", color="tab:red", label="measured peak reserved")
    ax.axhline(6000.0, color="black", linestyle=":", linewidth=1.2, label="6 GB dedicated VRAM")

    for r in rows:
        if r["exceeds_6gb"]:
            if r["d_model"] == 2560:
                offset = (8, -18)
                ha = "left"
            else:
                offset = (-12, -28)
                ha = "right"
            ax.annotate(
                f"d={r['d_model']}, L={r['n_layers']} (spill)",
                (r["params_m"], r["peak_res_mb"]),
                textcoords="offset points",
                xytext=offset,
                ha=ha,
                fontsize=7.5,
            )

    ax.set_xlim(-15, max(params) * 1.08)
    ax.set_ylim(-100, max(res) * 1.10)
    ax.set_xlabel("Parameter count (millions)")
    ax.set_ylabel("Memory (MB)")
    ax.set_title("Peak VRAM vs parameter count on RTX 4050 Laptop (6 GB dedicated)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    out = FIGS / "fig4_vram_vs_params.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"wrote {out}")


def fig5_time_energy_vs_width(metas):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    colors = {0.3: "tab:blue", 0.5: "tab:orange"}
    xpos = {64: 0, 128: 1, 256: 2}

    ax = axes[0]
    for frac in FRACS:
        for width in WIDTHS:
            vals = [
                m["wall_time_s"] for m in metas
                if abs(float(m["args"]["train_frac"]) - frac) < 1e-6
                and int(m["args"]["d_model"]) == width
                and m.get("wall_time_s") is not None
            ]
            if vals:
                xs = [xpos[width] + (i - (len(vals) - 1) / 2) * 0.06 for i in range(len(vals))]
                ax.scatter(xs, vals, color=colors[frac], alpha=0.35, s=22)
        med_x, med_y = [], []
        for width in WIDTHS:
            vals = [
                m["wall_time_s"] for m in metas
                if abs(float(m["args"]["train_frac"]) - frac) < 1e-6
                and int(m["args"]["d_model"]) == width
                and m.get("wall_time_s") is not None
            ]
            if vals:
                med_x.append(xpos[width])
                med_y.append(median(vals))
        if med_x:
            ax.plot(med_x, med_y, marker="o", color=colors[frac], linewidth=1.8,
                    label=f"frac={frac} median")
    ax.set_xticks([xpos[w] for w in WIDTHS])
    ax.set_xticklabels([str(w) for w in WIDTHS])
    ax.set_xlim(-0.35, 2.35)
    ax.set_xlabel("Model width (d_model)")
    ax.set_ylabel("Wall time for 30k steps (s)")
    ax.set_title("Training time vs width")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.25)

    ax = axes[1]
    for frac in FRACS:
        for width in WIDTHS:
            vals = []
            for m in metas:
                if (
                    abs(float(m["args"]["train_frac"]) - frac) < 1e-6
                    and int(m["args"]["d_model"]) == width
                ):
                    eg, _, _, _ = energy_fields(m)
                    if eg is not None:
                        vals.append(eg)
            if vals:
                xs = [xpos[width] + (i - (len(vals) - 1) / 2) * 0.06 for i in range(len(vals))]
                ax.scatter(xs, vals, color=colors[frac], alpha=0.35, s=22)
        med_x, med_y = [], []
        for width in WIDTHS:
            vals = []
            for m in metas:
                if (
                    abs(float(m["args"]["train_frac"]) - frac) < 1e-6
                    and int(m["args"]["d_model"]) == width
                ):
                    eg, _, _, _ = energy_fields(m)
                    if eg is not None:
                        vals.append(eg)
            if vals:
                med_x.append(xpos[width])
                med_y.append(median(vals))
        if med_x:
            ax.plot(med_x, med_y, marker="o", color=colors[frac], linewidth=1.8,
                    label=f"frac={frac} median")
    ax.set_xticks([xpos[w] for w in WIDTHS])
    ax.set_xticklabels([str(w) for w in WIDTHS])
    ax.set_xlim(-0.35, 2.35)
    ax.set_xlabel("Model width (d_model)")
    ax.set_ylabel("Gross energy per run (kJ)")
    ax.set_title("Energy vs width (30k steps)")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    out = FIGS / "fig5_time_energy_vs_width.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"wrote {out}")


def appendix_table(metas):
    rows = []
    for m in metas:
        a = m["args"]
        eg, en, mean_p, idle_p = energy_fields(m)
        g_val = (
            m.get("G")
            if m.get("G") is not None
            else f"\\(>{a.get('max_steps')}\\) (censored)"
        )
        gap_val = m.get("gap") if m.get("gap") is not None else "--"
        rows.append({
            "train_frac": float(a["train_frac"]),
            "wd": float(a["wd"]),
            "width": int(a["d_model"]),
            "seed": int(a["seed"]),
            "params": m.get("n_params"),
            "M": m.get("M"),
            "G": g_val,
            "gap": gap_val,
            "censored": m.get("censored"),
            "wall_time_s": round(m["wall_time_s"], 1) if m.get("wall_time_s") else None,
            "peak_reserved_MB": round(m["peak_reserved_MB"], 1) if m.get("peak_reserved_MB") else None,
            "idle_power_W": round(idle_p, 2) if idle_p is not None else None,
            "mean_power_W": round(mean_p, 2) if mean_p is not None else None,
            "max_temp_C": round(m["max_temp_C"], 1) if m.get("max_temp_C") else None,
            "energy_gross_kJ": round(eg, 2) if eg is not None else None,
            "energy_net_kJ": round(en, 2) if en is not None else None,
        })

    rows.sort(key=lambda r: (
        r["train_frac"], r["wd"], r["width"], r["seed"]
    ))

    csv_out = REPORT / "appendix_table_54.csv"
    with open(csv_out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Page-break-safe longtable so all 54 rows render cleanly
    tex_out = REPORT / "appendix_table_54.tex"
    with open(tex_out, "w") as f:
        f.write("{\\scriptsize\n")
        f.write("\\setlength{\\tabcolsep}{3pt}\n")
        f.write("\\begin{longtable}{rrrrrrrrrrr}\n\\hline\n")
        header = (
            "frac & wd & width & seed & M & G & gap & time(s) & "
            "VRAM(MB) & power(W) & E(kJ) \\\\\n"
        )
        f.write(header)
        f.write("\\hline\n\\endfirsthead\n\\hline\n")
        f.write(header)
        f.write("\\hline\n\\endhead\n")
        f.write("\\hline\n\\multicolumn{11}{r}{\\textit{Continued on next page}} \\\\\n\\endfoot\n")
        f.write("\\hline\n\\endlastfoot\n")
        for r in rows:
            f.write(
                f"{r['train_frac']:.1f} & {r['wd']:.1f} & {r['width']} & {r['seed']} & "
                f"{r['M']} & {r['G']} & {r['gap']} & {r['wall_time_s']} & "
                f"{r['peak_reserved_MB']} & {r['mean_power_W']} & {r['energy_gross_kJ']} \\\\\n"
            )
        f.write("\\end{longtable}\n}\n")

    print(f"wrote {csv_out} ({len(rows)} rows)")
    print(f"wrote {tex_out} (longtable, {len(rows)} rows)")


if __name__ == "__main__":
    metas = load_phase5_metas()
    print(f"Loaded {len(metas)} unique Phase 5 configs")
    if len(metas) != 54:
        print("WARNING: expected 54 configs; check missing/extra meta files")
    fig1_representative()
    fig2_G_vs_wd(metas)
    fig3_gap_vs_width(metas)
    fig4_vram_vs_params()
    fig5_time_energy_vs_width(metas)
    appendix_table(metas)