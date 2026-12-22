import argparse
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "logs"


def make_name(cfg):
    return (
        f"frac{cfg['train_frac']}_seed{cfg['seed']}"
        f"_d{cfg['d_model']}_wd{cfg['wd']}"
    )


def run_config(cfg, max_steps, eval_every):
    name = make_name(cfg)
    csv_path = LOGS / f"{name}.csv"
    if csv_path.exists():
        print(f"SKIP {name} (log already exists)")
        return

    cmd = [
        sys.executable, "train.py",
        "--train_frac", str(cfg["train_frac"]),
        "--seed", str(cfg["seed"]),
        "--d_model", str(cfg["d_model"]),
        "--n_layers", str(cfg.get("n_layers", 2)),
        "--n_heads", str(cfg.get("n_heads", 4)),
        "--wd", str(cfg["wd"]),
        "--lr", str(cfg.get("lr", 1e-3)),
        "--max_steps", str(max_steps),
        "--eval_every", str(eval_every),
        "--run_name", name,
    ]
    print(f"\n>>> RUN {name}")
    subprocess.run(cmd, cwd=Path(__file__).resolve().parent, check=False)


def phase4_configs():
    # pilot already has frac=0.3, seed=0, d=128, wd=1.0
    return [
        {"train_frac": 0.3, "seed": 1, "d_model": 128, "wd": 1.0},
        {"train_frac": 0.3, "seed": 2, "d_model": 128, "wd": 1.0},
        {"train_frac": 0.3, "seed": 0, "d_model": 128, "wd": 0.0},   # control
        {"train_frac": 0.1, "seed": 0, "d_model": 128, "wd": 1.0},   # small fraction
    ]


def phase5_configs():
    cfgs = []
    for wd in [0.0, 0.3, 1.0]:
        for frac in [0.3, 0.5]:
            for width in [64, 128, 256]:
                for seed in [0, 1, 2]:
                    cfgs.append({
                        "train_frac": frac,
                        "seed": seed,
                        "d_model": width,
                        "wd": wd,
                    })
    return cfgs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, choices=[4, 5], required=True)
    ap.add_argument("--max_steps", type=int, default=30000)
    ap.add_argument("--eval_every", type=int, default=100)
    args = ap.parse_args()

    LOGS.mkdir(exist_ok=True)
    cfgs = phase4_configs() if args.phase == 4 else phase5_configs()

    random.Random(42).shuffle(cfgs)  # randomise order per plan

    for cfg in cfgs:
        run_config(cfg, args.max_steps, args.eval_every)