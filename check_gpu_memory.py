#!/usr/bin/env python3
"""
Quick GPU memory checker.
"""
import torch

print("=" * 60)
print("GPU MEMORY STATUS")
print("=" * 60)

if not torch.cuda.is_available():
    print("❌ CUDA not available")
    exit(1)

for i in range(torch.cuda.device_count()):
    print(f"\nGPU {i}: {torch.cuda.get_device_name(i)}")
    props = torch.cuda.get_device_properties(i)
    print(f"  Total memory: {props.total_memory / 1e9:.2f} GB")
    
    allocated = torch.cuda.memory_allocated(i) / 1e9
    reserved = torch.cuda.memory_reserved(i) / 1e9
    free = (props.total_memory - reserved * 1e9) / 1e9
    
    print(f"  Allocated: {allocated:.2f} GB")
    print(f"  Reserved: {reserved:.2f} GB")
    print(f"  Free: {free:.2f} GB")
    
    if allocated > 1.0:
        print(f"  ⚠️  WARNING: {allocated:.2f} GB in use!")
    else:
        print(f" ✅ Available for training")

print("\n" + "=" * 60)
