import torch

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available:  {torch.cuda.is_available()}")
print(f"MPS available:   {torch.backends.mps.is_available()}")

if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
    print("GPU: Apple Silicon (MPS)")
else:
    device = torch.device("cpu")
    print("No GPU found, using CPU")

# Quick sanity check: run a small matrix multiply on the chosen device
x = torch.rand(3, 3, device=device)
y = x @ x
print(f"Test tensor computed on: {y.device}")
