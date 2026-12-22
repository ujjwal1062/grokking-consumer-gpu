import argparse
import csv
import json
import subprocess
import threading
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from data import build_dataset
from model import GrokkingTransformer, VOCAB_SIZE, N_CLASSES

# Try pynvml; if it fails in Python, fall back to nvidia-smi subprocess.
HAS_NVML = False
_nvml_handle = None
try:
    import pynvml
    pynvml.nvmlInit()
    _nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    HAS_NVML = True
except Exception:
    HAS_NVML = False
    _nvml_handle = None


def _sample_nvidia_smi():
    """Return (power_W, temp_C, clock_MHz) using nvidia-smi, or (None, None, None)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=power.draw,temperature.gpu,clocks.sm",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        return float(parts[0]), float(parts[1]), float(parts[2])
    except Exception:
        return None, None, None


def read_gpu_stats():
    """Try pynvml first; if unavailable, use nvidia-smi."""
    if HAS_NVML:
        try:
            p = pynvml.nvmlDeviceGetPowerUsage(_nvml_handle) / 1000.0
            t = pynvml.nvmlDeviceGetTemperature(
                _nvml_handle, pynvml.NVML_TEMPERATURE_GPU
            )
            c = pynvml.nvmlDeviceGetClockInfo(
                _nvml_handle, pynvml.NVML_CLOCK_GRAPHICS
            )
            return float(p), float(t), float(c)
        except Exception:
            pass
    return _sample_nvidia_smi()


class PowerSampler(threading.Thread):
    def __init__(self, interval=0.5):
        super().__init__(daemon=True)
        self.interval = interval
        self.stop_event = threading.Event()
        self.power_W = []
        self.temp_C = []
        self.clock_MHz = []

    def run(self):
        while not self.stop_event.is_set():
            p, t, c = read_gpu_stats()
            if p is not None and t is not None and c is not None:
                self.power_W.append(p)
                self.temp_C.append(t)
                self.clock_MHz.append(c)
            self.stop_event.wait(self.interval)

    def stop(self):
        self.stop_event.set()
        self.join(timeout=2)


def capture_idle_baseline(duration_s=1.5, interval_s=0.5):
    """Sample idle GPU stats before training starts."""
    samples = []
    n = max(1, int(round(duration_s / interval_s)))
    for i in range(n):
        p, t, c = read_gpu_stats()
        if p is not None:
            samples.append((p, t, c))
        if i < n - 1:
            time.sleep(interval_s)
    if not samples:
        return None, None, None
    return (
        sum(x[0] for x in samples) / len(samples),
        sum(x[1] for x in samples) / len(samples),
        sum(x[2] for x in samples) / len(samples),
    )


@torch.no_grad()
def evaluate(model, x, y, batch_size=1024):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    n = x.shape[0]
    for i in range(0, n, batch_size):
        xb = x[i:i + batch_size]
        yb = y[i:i + batch_size]
        logits = model(xb)
        loss = F.cross_entropy(logits, yb, reduction="sum")
        total_loss += loss.item()
        total_correct += (logits.argmax(dim=-1) == yb).sum().item()
    model.train()
    return total_loss / n, total_correct / n


def find_M_G(records):
    M = None
    for r in records:
        if r["train_acc"] >= 0.99:
            M = r["step"]
            break

    G = None
    vals = [r["val_acc"] for r in records]
    steps = [r["step"] for r in records]
    for i in range(len(records) - 5):
        if all(v >= 0.99 for v in vals[i:i + 6]):
            G = steps[i]
            break

    gap = (G - M) if (M is not None and G is not None) else None
    return M, G, gap


def plot_curve(records, run_name, out_path, max_steps):
    steps = [r["step"] for r in records]
    tr_acc = [r["train_acc"] for r in records]
    va_acc = [r["val_acc"] for r in records]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = [s if s > 0 else 0.5 for s in steps]
    ax.plot(x, tr_acc, label="train accuracy", linewidth=1.8)
    ax.plot(x, va_acc, label="validation accuracy", linewidth=1.8)
    ax.set_xscale("log")
    ax.set_xlabel("step (log scale)")
    ax.set_ylabel("accuracy")
    ax.set_ylim(-0.02, 1.05)
    ax.axhline(0.99, color="gray", linestyle="--", linewidth=0.8, label="0.99 threshold")
    ax.set_title(f"{run_name} (budget {max_steps})")
    ax.legend()
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--wd", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max_steps", type=int, default=30000)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--run_name", type=str, default=None)
    args = ap.parse_args()

    run_name = args.run_name or (
        f"frac{args.train_frac}_seed{args.seed}_d{args.d_model}_wd{args.wd}"
    )

    root = Path(__file__).resolve().parent.parent
    log_dir = root / "logs"
    fig_dir = root / "figures"
    log_dir.mkdir(exist_ok=True)
    fig_dir.mkdir(exist_ok=True)

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Capture idle baseline before allocating/training
    idle_p, idle_t, idle_c = capture_idle_baseline(duration_s=1.5, interval_s=0.5)

    (x_tr, y_tr), (x_va, y_va) = build_dataset(args.train_frac, args.seed)
    x_tr, y_tr = x_tr.to(device), y_tr.to(device)
    x_va, y_va = x_va.to(device), y_va.to(device)

    model = GrokkingTransformer(
        vocab_size=VOCAB_SIZE,
        n_classes=N_CLASSES,
        seq_len=3,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        mlp_hidden=4 * args.d_model,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.98),
        weight_decay=args.wd,
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t_start = time.perf_counter()

    sampler = PowerSampler(interval=0.5)
    sampler.start()

    records = []
    tr_loss, tr_acc = evaluate(model, x_tr, y_tr)
    va_loss, va_acc = evaluate(model, x_va, y_va)
    records.append({
        "step": 0,
        "train_loss": tr_loss,
        "train_acc": tr_acc,
        "val_loss": va_loss,
        "val_acc": va_acc,
    })
    print(
        f"step     0 | tr_loss {tr_loss:.4f} tr_acc {tr_acc:.4f} | "
        f"va_loss {va_loss:.4f} va_acc {va_acc:.4f}"
    )

    model.train()
    for step in range(1, args.max_steps + 1):
        opt.zero_grad(set_to_none=True)
        logits = model(x_tr)
        loss = F.cross_entropy(logits, y_tr)
        loss.backward()
        opt.step()

        if step % args.eval_every == 0 or step == args.max_steps:
            tr_loss, tr_acc = evaluate(model, x_tr, y_tr)
            va_loss, va_acc = evaluate(model, x_va, y_va)
            records.append({
                "step": step,
                "train_loss": tr_loss,
                "train_acc": tr_acc,
                "val_loss": va_loss,
                "val_acc": va_acc,
            })
            if step % (args.eval_every * 10) == 0 or step == args.eval_every:
                print(
                    f"step {step:5d} | tr_loss {tr_loss:.4f} tr_acc {tr_acc:.4f} | "
                    f"va_loss {va_loss:.4f} va_acc {va_acc:.4f}"
                )

    torch.cuda.synchronize()
    wall_time = time.perf_counter() - t_start
    sampler.stop()

    peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_res_mb = torch.cuda.max_memory_reserved() / (1024 ** 2)

    csv_path = log_dir / f"{run_name}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["step", "train_loss", "train_acc", "val_loss", "val_acc"]
        )
        writer.writeheader()
        writer.writerows(records)

    M, G, gap = find_M_G(records)

    mean_power = (
        sum(sampler.power_W) / len(sampler.power_W) if sampler.power_W else None
    )
    max_temp = max(sampler.temp_C) if sampler.temp_C else None
    mean_temp = (
        sum(sampler.temp_C) / len(sampler.temp_C) if sampler.temp_C else None
    )
    mean_clock = (
        sum(sampler.clock_MHz) / len(sampler.clock_MHz) if sampler.clock_MHz else None
    )
    max_clock = max(sampler.clock_MHz) if sampler.clock_MHz else None

    energy_J_gross = (
        mean_power * wall_time if mean_power is not None else None
    )
    energy_J_net = (
        (mean_power - idle_p) * wall_time
        if (mean_power is not None and idle_p is not None)
        else None
    )

    meta = {
        "run_name": run_name,
        "args": vars(args),
        "n_params": n_params,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0)
        if torch.cuda.is_available()
        else None,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "M": M,
        "G": G,
        "gap": gap,
        "censored": G is None,
        "wall_time_s": wall_time,
        "peak_allocated_MB": peak_alloc_mb,
        "peak_reserved_MB": peak_res_mb,
        "nvml_available_python": HAS_NVML,
        "idle_power_W": idle_p,
        "idle_temp_C": idle_t,
        "idle_clock_MHz": idle_c,
        "mean_power_W": mean_power,
        "mean_temp_C": mean_temp,
        "max_temp_C": max_temp,
        "mean_clock_MHz": mean_clock,
        "max_clock_MHz": max_clock,
        "energy_J_gross": energy_J_gross,
        "energy_J_net": energy_J_net,
        "energy_Wh_gross": (energy_J_gross / 3600.0)
        if energy_J_gross is not None
        else None,
        "energy_Wh_net": (energy_J_net / 3600.0)
        if energy_J_net is not None
        else None,
    }
    meta_path = log_dir / f"{run_name}_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    fig_path = fig_dir / f"{run_name}_acc.png"
    plot_curve(records, run_name, fig_path, args.max_steps)

    print("\n--- summary ---")
    print(f"run: {run_name}")
    print(f"params: {n_params:,}")
    print(f"M (memorised step): {M}")
    print(f"G (generalised step): {G if G is not None else 'CENSORED (> budget)'}")
    print(f"grokking gap G-M: {gap if gap is not None else 'N/A'}")
    print(
        f"wall time: {wall_time:.1f} s | peak alloc {peak_alloc_mb:.1f} MB | "
        f"peak res {peak_res_mb:.1f} MB"
    )
    print(
        f"power: idle {idle_p} W | mean {mean_power} W | "
        f"temp max {max_temp} C | clock mean {mean_clock} MHz"
    )
    print(f"energy gross: {energy_J_gross} J | net: {energy_J_net} J")
    print(f"logs: {csv_path}")
    print(f"meta: {meta_path}")
    print(f"figure: {fig_path}")


if __name__ == "__main__":
    main()