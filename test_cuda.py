import torch

print("Torch version:", torch.__version__)
print("Torch CUDA version:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    idx = torch.cuda.current_device()
    print("GPU:", torch.cuda.get_device_name(idx))
    x = torch.randn(1024, 1024, device="cuda")
    y = x @ x
    print("CUDA test tensor mean:", y.mean().item())
else:
    print("CUDA is not available. You installed CPU PyTorch or your NVIDIA driver/CUDA setup is broken.")