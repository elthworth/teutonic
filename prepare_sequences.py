#!/usr/bin/env python3
"""
Prepare and save training sequences to disk for efficient reuse.

This script downloads and tokenizes datasets once, then saves them to disk.
Training scripts can then load pre-prepared sequences instantly instead of
re-downloading and re-processing datasets every time.

Usage:
    # Prepare 100K sequences (default)
    python3 prepare_sequences.py
    
    # Prepare 200K sequences
    python3 prepare_sequences.py --num-samples 200000
    
    # Custom output location
    python3 prepare_sequences.py --output-dir /path/to/sequences
"""
import argparse
import logging
import pickle
from pathlib import Path

import torch
from datasets import load_dataset, interleave_datasets
from transformers import AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("prepare_sequences")


def load_mixed_data(tokenizer, num_samples=100000, seq_len=2048):
    """Load mixed high-quality datasets."""
    log.info("Loading MIXED high-quality datasets...")
    log.info("  - 60% FineWeb (premium web text)")
    log.info("  - 25% C4 (clean crawl)")
    log.info("  - 15% Cosmopedia (educational)")
    
    # Load datasets in streaming mode
    try:
        fineweb = load_dataset(
            "HuggingFaceFW/fineweb",
            name="sample-10BT",
            split="train",
            streaming=True
        )
        log.info("✅ FineWeb loaded")
    except Exception as e:
        log.warning(f"FineWeb failed: {e}, falling back to C4 only")
        fineweb = None
    
    try:
        c4 = load_dataset(
            "allenai/c4",
            "en",
            split="train",
            streaming=True
        )
        log.info("✅ C4 loaded")
    except Exception as e:
        log.warning(f"C4 failed: {e}")
        c4 = None
    
    try:
        cosmopedia = load_dataset(
            "HuggingFaceTB/cosmopedia",
            split="train",
            streaming=True
        )
        log.info("✅ Cosmopedia loaded")
    except Exception as e:
        log.warning(f"Cosmopedia failed: {e}")
        cosmopedia = None
    
    # Mix datasets
    available = [d for d in [fineweb, c4, cosmopedia] if d is not None]
    if len(available) == 0:
        log.error("No datasets available! Cannot continue.")
        return None
    
    if len(available) == 1:
        dataset = available[0]
        log.info("Using single dataset")
    elif len(available) == 2:
        dataset = interleave_datasets(available, probabilities=[0.7, 0.3], seed=42)
        log.info("Mixing 2 datasets")
    else:
        dataset = interleave_datasets(available, probabilities=[0.6, 0.25, 0.15], seed=42)
        log.info("Mixing 3 datasets (optimal)")
    
    log.info(f"Tokenizing and preparing {num_samples} sequences...")
    sequences = []
    buffer = []
    
    for i, example in enumerate(dataset):
        if i % 2000 == 0 and i > 0:
            log.info(f"  Processed {i} documents, collected {len(sequences)} sequences...")
        
        if len(sequences) >= num_samples:
            break
        
        # Get text field (different datasets have different field names)
        text = example.get('text') or example.get('content') or str(example)
        
        # Tokenize
        tokens = tokenizer.encode(text, add_special_tokens=False, max_length=seq_len*2, truncation=True)
        buffer.extend(tokens)
        
        # Pack into sequences
        while len(buffer) >= seq_len:
            sequences.append(buffer[:seq_len])
            buffer = buffer[seq_len:]
    
    log.info(f"✅ Prepared {len(sequences)} sequences of length {seq_len}")
    return sequences


def main():
    parser = argparse.ArgumentParser(description="Prepare and save training sequences")
    
    parser.add_argument("--num-samples", type=int, default=100000,
                       help="Number of sequences to prepare")
    parser.add_argument("--seq-len", type=int, default=2048,
                       help="Sequence length")
    parser.add_argument("--tokenizer", default="google/gemma-2-2b",
                       help="Tokenizer to use (should match model)")
    parser.add_argument("--output-dir", default="/tmp/teutonic/sequences",
                       help="Where to save sequences")
    parser.add_argument("--name", default="train_100k",
                       help="Name for this sequence set")
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    log.info("=" * 60)
    log.info("SEQUENCE PREPARATION")
    log.info("=" * 60)
    log.info(f"Number of sequences: {args.num_samples}")
    log.info(f"Sequence length: {args.seq_len}")
    log.info(f"Output directory: {output_dir}")
    log.info(f"Dataset name: {args.name}")
    log.info("")
    
    # Load tokenizer
    log.info("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    log.info(f"✅ Loaded tokenizer: {args.tokenizer}")
    log.info("")
    
    # Prepare sequences
    sequences = load_mixed_data(tokenizer, args.num_samples, args.seq_len)
    
    if sequences is None or len(sequences) == 0:
        log.error("Failed to prepare sequences!")
        return 1
    
    # Save sequences
    log.info("")
    log.info("Saving sequences to disk...")
    
    output_file = output_dir / f"{args.name}.pkl"
    with open(output_file, 'wb') as f:
        pickle.dump({
            'sequences': sequences,
            'num_samples': len(sequences),
            'seq_len': args.seq_len,
            'tokenizer': args.tokenizer
        }, f)
    
    log.info(f"✅ Saved {len(sequences)} sequences to {output_file}")
    
    # Save metadata
    meta_file = output_dir / f"{args.name}.txt"
    with open(meta_file, 'w') as f:
        f.write(f"Sequences: {len(sequences)}\n")
        f.write(f"Sequence length: {args.seq_len}\n")
        f.write(f"Tokenizer: {args.tokenizer}\n")
        f.write(f"Total tokens: {len(sequences) * args.seq_len:,}\n")
    
    log.info(f"✅ Saved metadata to {meta_file}")
    log.info("")
    log.info("=" * 60)
    log.info("DONE!")
    log.info("=" * 60)
    log.info(f"To use in training, add: --sequences-file {output_file}")
    
    return 0


if __name__ == "__main__":
    exit(main())
