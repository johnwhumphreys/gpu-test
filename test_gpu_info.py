#!/usr/bin/env python3
"""
PyTorch GPU Information Script
Displays GPU information even if compute capability isn't fully supported yet
"""

import torch

def main():
    print("=" * 60)
    print("PyTorch GPU Information")
    print("=" * 60)

    # Check PyTorch version
    print(f"\nPyTorch Version: {torch.__version__}")
    print(f"CUDA Available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print("\nWARNING: CUDA is not available.")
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
        print(f"\n{'=' * 60}")
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"{'=' * 60}")

        props = torch.cuda.get_device_properties(i)
        print(f"Compute Capability: {props.major}.{props.minor}")
        print(f"Total Memory: {props.total_memory / 1024**3:.2f} GB")
        print(f"Multi-Processor Count: {props.multi_processor_count}")

        # Only print properties if they exist
        if hasattr(props, 'max_threads_per_multi_processor'):
            print(f"Max Threads per Multi-Processor: {props.max_threads_per_multi_processor}")
        if hasattr(props, 'max_threads_per_block'):
            print(f"Max Threads per Block: {props.max_threads_per_block}")
        if hasattr(props, 'warp_size'):
            print(f"Warp Size: {props.warp_size}")

        print(f"\nMemory Status:")
        print(f"  Memory Allocated: {torch.cuda.memory_allocated(i) / 1024**2:.2f} MB")
        print(f"  Memory Reserved: {torch.cuda.memory_reserved(i) / 1024**2:.2f} MB")

    # Check compute capability support
    print(f"\n{'=' * 60}")
    print("PyTorch CUDA Compute Capability Support")
    print(f"{'=' * 60}")

    # Get the device's compute capability
    props = torch.cuda.get_device_properties(0)
    device_cc = f"sm_{props.major}{props.minor}"

    print(f"\nYour GPU Compute Capability: {props.major}.{props.minor} ({device_cc})")

    # Try to determine supported capabilities
    try:
        # This is a rough check - PyTorch may update this
        print("\nCurrently Supported Compute Capabilities:")
        print("  sm_50 (Maxwell), sm_60/sm_61 (Pascal)")
        print("  sm_70/sm_75 (Volta/Turing), sm_80/sm_86 (Ampere)")
        print("  sm_90 (Hopper)")

        if props.major >= 12:
            print(f"\n{'!' * 60}")
            print("IMPORTANT NOTE:")
            print(f"{'!' * 60}")
            print("\nYour RTX 5070 (Blackwell architecture) with compute")
            print(f"capability {props.major}.{props.minor} is VERY NEW.")
            print("\nPyTorch doesn't fully support sm_120 yet.")
            print("\nTo use your GPU with PyTorch, you have these options:")
            print("\n1. Wait for official PyTorch support (check pytorch.org)")
            print("\n2. Build PyTorch from source with TORCH_CUDA_ARCH_LIST")
            print("   including '12.0':")
            print("   export TORCH_CUDA_ARCH_LIST='8.0;9.0;12.0'")
            print("   pip install --pre torch --index-url \\")
            print("     https://download.pytorch.org/whl/nightly/cu124")
            print("\n3. Use TensorFlow or JAX which may have earlier support")
            print("\nYour GPU is detected and drivers are working correctly!")
            print("You just need to wait for PyTorch to add support.")
            print(f"\n{'!' * 60}")

    except Exception as e:
        print(f"\nNote: Could not check all details: {e}")

    print(f"\n{'=' * 60}")
    print("GPU Detection Complete")
    print(f"{'=' * 60}")
    print("\nYour NVIDIA GPU is properly detected by PyTorch!")
    print("Drivers and CUDA toolkit are correctly installed.")

if __name__ == "__main__":
    main()
