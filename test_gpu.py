#!/usr/bin/env python3
"""
PyTorch GPU Test Script
Tests NVIDIA GPU availability and performs a simple computation
"""

import torch
import time

def main():
    print("=" * 60)
    print("PyTorch GPU Test")
    print("=" * 60)

    # Check PyTorch version
    print(f"\nPyTorch Version: {torch.__version__}")

    # Check CUDA availability
    print(f"CUDA Available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print("\nWARNING: CUDA is not available. GPU test cannot proceed.")
        print("Make sure you have:")
        print("  1. An NVIDIA GPU installed")
        print("  2. NVIDIA drivers installed")
        print("  3. CUDA toolkit compatible with your driver")
        return

    # CUDA device information
    print(f"CUDA Version: {torch.version.cuda}")
    print(f"cuDNN Version: {torch.backends.cudnn.version()}")
    print(f"Number of GPUs: {torch.cuda.device_count()}")

    # Get GPU details
    for i in range(torch.cuda.device_count()):
        print(f"\nGPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"  Memory Allocated: {torch.cuda.memory_allocated(i) / 1024**2:.2f} MB")
        print(f"  Memory Reserved: {torch.cuda.memory_reserved(i) / 1024**2:.2f} MB")
        props = torch.cuda.get_device_properties(i)
        print(f"  Total Memory: {props.total_memory / 1024**3:.2f} GB")
        print(f"  Compute Capability: {props.major}.{props.minor}")

    # Perform a simple GPU computation test
    print("\n" + "=" * 60)
    print("Running GPU Computation Test")
    print("=" * 60)

    device = torch.device("cuda:0")

    # Create large tensors
    size = 5000
    print(f"\nCreating {size}x{size} matrices...")

    # CPU computation
    a_cpu = torch.randn(size, size)
    b_cpu = torch.randn(size, size)

    start = time.time()
    c_cpu = torch.matmul(a_cpu, b_cpu)
    cpu_time = time.time() - start
    print(f"CPU Matrix Multiplication Time: {cpu_time:.4f} seconds")

    # GPU computation
    a_gpu = torch.randn(size, size, device=device)
    b_gpu = torch.randn(size, size, device=device)

    # Warm up GPU
    _ = torch.matmul(a_gpu, b_gpu)
    torch.cuda.synchronize()

    start = time.time()
    c_gpu = torch.matmul(a_gpu, b_gpu)
    torch.cuda.synchronize()
    gpu_time = time.time() - start
    print(f"GPU Matrix Multiplication Time: {gpu_time:.4f} seconds")

    speedup = cpu_time / gpu_time
    print(f"\nSpeedup: {speedup:.2f}x faster on GPU")

    # Memory check after computation
    print(f"\nGPU Memory After Computation:")
    print(f"  Memory Allocated: {torch.cuda.memory_allocated(0) / 1024**2:.2f} MB")
    print(f"  Memory Reserved: {torch.cuda.memory_reserved(0) / 1024**2:.2f} MB")

    print("\n" + "=" * 60)
    print("GPU Test Complete - Your GPU is working with PyTorch!")
    print("=" * 60)

if __name__ == "__main__":
    main()
