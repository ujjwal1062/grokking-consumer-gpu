import torch

print("torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print("GPU:", props.name)
    print(f"Total VRAM: {props.total_memory / 1e9:.2f} GB")
    print("CUDA build:", torch.version.cuda)
else:
    print("No CUDA — reinstall PyTorch with a CUDA wheel before continuing.")