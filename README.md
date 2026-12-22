# Grokking on a Consumer GPU

Reproducible modular-addition grokking experiment with GPU memory, time, and energy measurements on an NVIDIA GeForce RTX 4050 Laptop GPU (6.44 GB VRAM).

**Zenodo DOI (v1.1):** [10.5281/zenodo.25526844](https://doi.org/10.5281/zenodo.25526844)  
**Direct Zenodo record:** https://zenodo.org/records/25526844  
**Paper PDF:** `report/Grokking_Consumer_GPU_Report.pdf`

## Environment
- Python 3.12
- PyTorch 2.5.1+cu121, CUDA 12.1
- numpy, pandas, matplotlib, nvidia-ml-py
- NVIDIA GeForce RTX 4050 Laptop GPU (6.44 GB VRAM)

## Repository Layout
- `src/` — dataset, model, training loop, runner, hardware benchmark, summary/figure scripts, `cost_to_G.py`
- `logs/` — per-run CSV logs, `*_meta.json`, `summary_table.csv`, `stress_benchmark.csv`
- `figures/` — generated figures 1–5 (`fig1`–`fig5`)
- `report/` — `main.tex`, `references.bib`, `appendix_table_54.tex`, `appendix_table_54.csv`, `cost_to_g_table.csv`, compiled PDF

## Reproduce Figure 1 (representative grokking run)
```powershell
cd src
python train.py --train_frac 0.3 --seed 0 --d_model 128 --n_layers 2 --n_heads 4 --wd 1.0 --lr 1e-3 --max_steps 30000 --eval_every 100 --run_name frac0.3_seed0_d128_wd1.0