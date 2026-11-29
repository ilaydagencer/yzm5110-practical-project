"""Print the Python, library and GPU details, then run one small computation.

Usage, from the repository folder with the project venv:
    python scripts/check_env.py
"""

import platform
import sys

import torch
import transformers

import askphoto


def main() -> None:
    print(f"askphoto      {askphoto.__version__}")
    print(f"Python        {platform.python_version()} ({sys.executable})")
    print(f"PyTorch       {torch.__version__}")
    print(f"Transformers  {transformers.__version__}")

    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_properties(0)
        print(f"GPU           {gpu.name}, {gpu.total_memory / 2**30:.1f} GB")
        device = "cuda"
    else:
        print("GPU           not found; the code will run on the CPU (slower)")
        device = "cpu"

    # A small matrix product checks that the device really computes.
    x = torch.ones(256, 256, device=device)
    assert float((x @ x)[0, 0]) == 256.0
    print(f"Test on {device}: OK")


if __name__ == "__main__":
    main()
