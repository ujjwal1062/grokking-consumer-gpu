import csv
import subprocess
import time
from pathlib import Path

import torch
from model import GrokkingTransformer, VOCAB_SIZE, N_CLASSES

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


def run_one(d_model, n_layers, batch_size=64, seq_len=32, steps=60, lr=1e-3):
    device = "cuda"
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = GrokkingTransformer(
        vocab_size=VOCAB_SIZE,
        n_classes=N_CLASSES,
        seq_len=seq_len,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=4,
        mlp_hidden=4 * d_model,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    theory_mb = n_params * 16 / (1024 ** 2)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.0)
    loss_fn = torch.nn.CrossEntropyLoss()

    x = torch.randint(0, VOCAB_SIZE, (batch_size, seq_len), device=device)
    y = torch.randint(0, N_CLASSES, (batch_size,), device=device)

    # Warmup
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        opt.step()

    torch.cuda.synchronize()
    start = time.perf_counter()
    power_samples, temp_samples, clock_samples = [], [], []

    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        opt.step()

        if step % 5 == 0:
            p, t, c = read_gpu_stats()
            if p is not None:
                power_samples.append(p)
                temp_samples.append(t)
                clock_samples.append(c)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_res_mb = torch.cuda.max_memory_reserved() / (1024 ** 2)
    sec_per_step = elapsed / steps
    tokens_per_sec = (batch_size * seq_len * steps) / elapsed

    avg_power = sum(power_samples) / len(power_samples) if power_samples else None
    max_temp = max(temp_samples) if temp_samples else None
    avg_clock = sum(clock_samples) / len(clock_samples) if clock_samples else None

    return {
        "d_model": d_model,
        "n_layers": n_layers,
        "params": n_params,
        "theory_mb": round(theory_mb, 2),
        "peak_alloc_mb": round(peak_alloc_mb, 2),
        "peak_res_mb": round(peak_res_mb, 2),
        "sec_per_step": round(sec_per_step, 5),
        "tokens_per_sec": round(tokens_per_sec, 1),
        "avg_power_W": round(avg_power, 3) if avg_power is not None else None,
        "max_temp_C": round(max_temp, 2) if max_temp is not None else None,
        "avg_clock_MHz": round(avg_clock, 1) if avg_clock is not None else None,
        "exceeds_6gb": peak_res_mb > 6000.0,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    logs_dir = root / "logs"
    logs_dir.mkdir(exist_ok=True)
    out_csv = logs_dir / "stress_benchmark.csv"

    print(f"NVML Python available: {HAS_NVML}")
    print("Stats test:", read_gpu_stats())

    configs = [
        (256, 2),
        (512, 2),
        (1024, 2),
        (1024, 4),
        (2048, 2),
        (2048, 4),
        (2048, 6),
        (2560, 4),
        (3072, 4),
    ]

    rows = []
    for d_model, n_layers in configs:
        try:
            r = run_one(d_model=d_model, n_layers=n_layers)
            rows.append(r)
            print(
                f"d={d_model:4d} L={n_layers} | params={r['params']/1e6:7.2f}M | "
                f"theory={r['theory_mb']:8.1f}MB | peak_alloc={r['peak_alloc_mb']:8.1f}MB | "
                f"peak_res={r['peak_res_mb']:8.1f}MB | {r['sec_per_step']*1000:7.2f} ms/step | "
                f"{r['tokens_per_sec']:9.0f} tok/s | P={r['avg_power_W']}W "
                f"T={r['max_temp_C']}C clk={r['avg_clock_MHz']}MHz | >6GB={r['exceeds_6gb']}"
            )
        except torch.cuda.OutOfMemoryError:
            print(f"d={d_model:4d} L={n_layers} | OOM")
            rows.append({
                "d_model": d_model, "n_layers": n_layers, "params": None,
                "theory_mb": None, "peak_alloc_mb": None, "peak_res_mb": None,
                "sec_per_step": None, "tokens_per_sec": None,
                "avg_power_W": None, "max_temp_C": None, "avg_clock_MHz": None,
                "exceeds_6gb": True,
            })
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"d={d_model:4d} L={n_layers} | ERROR: {e}")
            torch.cuda.empty_cache()

    if rows:
        with open(out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved benchmark table to: {out_csv}")