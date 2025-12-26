# PyTorch GPU Test

This project tests PyTorch with your NVIDIA GPU.

## Your GPU

**NVIDIA GeForce RTX 5070 Laptop GPU**
- Compute Capability: 12.0 (Blackwell architecture)
- Total Memory: 7.96 GB
- Multi-Processor Count: 36

## Current Status

Your GPU is **fully working** with PyTorch! The RTX 5070 (compute capability 12.0) is now supported with PyTorch 2.11+ and CUDA 12.8.

## Running the Test Scripts

Activate the virtual environment:
```bash
cd ~/code/gpu-test
source venv/bin/activate
```

Run the GPU information script:
```bash
python test_gpu_info.py
```

Run the full GPU test script (with matrix multiplication benchmark):
```bash
python test_gpu.py
```

## What's Installed

- Python 3.12 virtual environment
- PyTorch 2.11.0 (nightly build with CUDA 12.8)
- TorchVision 0.25.0
- All CUDA 12.8 libraries and dependencies

## Test Results

The GPU test successfully ran and showed:
- **7.66x speedup** on GPU vs CPU for matrix multiplication
- GPU computation working correctly
- Memory allocation working properly (392 MB used for test)

## Verification

Your setup is fully working:
- ✓ NVIDIA drivers installed
- ✓ CUDA 12.8 detected
- ✓ GPU detected by PyTorch
- ✓ RTX 5070 (sm_120) fully supported
- ✓ 7.96 GB VRAM available
- ✓ GPU computations running successfully

## Installing PyTorch with CUDA 12.8 Support

If you need to set this up again or on another machine with RTX 50 series:

```bash
pip3 install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128
```

Note: You'll need CUDA 12.8+ drivers installed. Get the latest from [NVIDIA CUDA Downloads](https://developer.nvidia.com/cuda-downloads).
