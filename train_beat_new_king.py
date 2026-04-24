#!/usr/bin/env python3
"""
Enhanced training script to beat the new strong king (conanedoAI/Teutonic-III-25).

This script uses:
- Current strong king as base
- More training steps (10,000)
- Larger training dataset (100K sequences)
- Mixed high-quality datasets (FineWeb + C4 + Cosmopedia)
- Optimized hyperparameters for fine-tuning
- More aggressive learning schedule

Usage:
    python3 train_beat_new_king.py --steps 10000
"""
import argparse
import logging
import os
import pickle
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset, interleave_datasets
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("train_beat_king")


def verify_weights_sanity(model):
    """Verify model passes all validator sanity checks."""
    log.info("Running weight sanity checks...")
    
    issues = []
    for name, param in model.named_parameters():
        data = param.data
        
        if not torch.isfinite(data).all():
            issues.append(f"Non-finite values in {name}")
            continue
        
        max_abs = data.abs().max().item()
        mean_abs = data.abs().mean().item()
        std = data.std().item()
        
        if max_abs > 5000:
            issues.append(f"{name}: max_abs={max_abs:.2f} > 5000")
        if mean_abs > 1000:
            issues.append(f"{name}: mean_abs={mean_abs:.2f} > 1000")
        if std > 1000:
            issues.append(f"{name}: std={std:.2f} > 1000")
        
        if 'norm' in name.lower() and 'weight' in name:
            if max_abs > 10.0:
                issues.append(f"{name}: norm max_abs={max_abs:.2f} > 10.0")
            if mean_abs > 2.0:
                issues.append(f"{name}: norm mean_abs={mean_abs:.2f} > 2.0")
            if std > 1.0:
                issues.append(f"{name}: norm std={std:.2f} > 1.0")
        
        if any(proj in name for proj in ['q_proj', 'k_proj', 'v_proj', 'o_proj', 
                                          'gate_proj', 'up_proj', 'down_proj']):
            if mean_abs < 1e-4:
                issues.append(f"{name}: proj mean_abs={mean_abs:.6f} < 1e-4")
    
    if issues:
        log.error("❌ Weight sanity check FAILED:")
        for issue in issues:
            log.error(f"  {issue}")
        return False
    else:
        log.info("✅ All weight sanity checks passed")
        return True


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


def train_model(model, tokenizer, sequences, args):
    """Train the model with optimized hyperparameters."""
    log.info("=" * 60)
    log.info("STARTING ENHANCED TRAINING")
    log.info("=" * 60)
    
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()
    
    # Enable gradient checkpointing to save memory (trades compute for memory)
    if args.use_gradient_checkpointing:
        if hasattr(model, 'gradient_checkpointing_enable'):
            model.gradient_checkpointing_enable()
            log.info("✅ Gradient checkpointing ENABLED (saves ~40% memory, slower)")
        else:
            log.warning("⚠️  Gradient checkpointing not available for this model")
    else:
        log.info("⚡ Gradient checkpointing DISABLED for maximum speed!")
    
    # Empty cache to start fresh
    torch.cuda.empty_cache()
    log.info(f"📊 Initial GPU memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    
    # Enhanced optimizer settings
    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=args.weight_decay
    )
    
    # Cosine annealing with warmup
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=args.steps - args.warmup_steps,
        eta_min=args.learning_rate * 0.05  # Lower min LR for better convergence
    )
    
    # Training loop
    start_time = time.time()
    total_tokens = 0
    initial_loss = None
    best_loss = float('inf')
    
    for step in range(args.steps):
        # Sample batch - total size is batch_size * gradient_accumulation
        total_batch_size = args.batch_size * args.gradient_accumulation
        batch_idx = torch.randint(0, len(sequences), (total_batch_size,))
        batch_sequences = [sequences[i] for i in batch_idx]
        
        # Convert to tensors
        input_ids = torch.tensor(batch_sequences, dtype=torch.long, device=device)
        
        if step == 0:
            log.info(f"DEBUG: total_batch_size={total_batch_size}, input_ids.shape={input_ids.shape}")
        
        # Forward pass with gradient accumulation
        total_loss = 0.0
        optimizer.zero_grad()
        
        for micro_step in range(args.gradient_accumulation):
            start_idx = micro_step * args.batch_size
            end_idx = start_idx + args.batch_size
            micro_input_ids = input_ids[start_idx:end_idx]
            
            if step == 0 and micro_step == 0:
                log.info(f"DEBUG: micro_step={micro_step}, start_idx={start_idx}, end_idx={end_idx}, micro_input_ids.shape={micro_input_ids.shape}")
            
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                outputs = model(micro_input_ids, labels=micro_input_ids)
                loss = outputs.loss / args.gradient_accumulation
            
            loss.backward()
            total_loss += loss.item()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        
        # Clear cache periodically to prevent fragmentation
        if step % 50 == 0:
            torch.cuda.empty_cache()
        
        # Optimizer step with warmup
        if step < args.warmup_steps:
            lr_scale = (step + 1) / args.warmup_steps
            for param_group in optimizer.param_groups:
                param_group['lr'] = args.learning_rate * lr_scale
        else:
            scheduler.step()
        
        optimizer.step()
        
        # Track metrics
        current_loss = total_loss * args.gradient_accumulation
        if initial_loss is None:
            initial_loss = current_loss
        
        if current_loss < best_loss:
            best_loss = current_loss
        
        total_tokens += args.batch_size * 2048
        elapsed = time.time() - start_time
        tokens_per_sec = total_tokens / elapsed if elapsed > 0 else 0
        
        # Log progress
        if step % args.log_interval == 0 or step == args.steps - 1:
            current_lr = optimizer.param_groups[0]['lr']
            improvement = initial_loss - current_loss
            gpu_mem = torch.cuda.memory_allocated() / 1e9
            gpu_reserved = torch.cuda.memory_reserved() / 1e9
            log.info(
                f"Step {step:5d}/{args.steps} | "
                f"Loss: {current_loss:.4f} | "
                f"Best: {best_loss:.4f} | "
                f"Imp: {improvement:.4f} | "
                f"LR: {current_lr:.2e} | "
                f"Tok/s: {tokens_per_sec:.0f} | "
                f"GPU: {gpu_mem:.1f}/{gpu_reserved:.1f}GB"
            )
        
        # Checkpoint
        if args.checkpoint_interval > 0 and step > 0 and step % args.checkpoint_interval == 0:
            checkpoint_dir = Path(args.output_dir) / f"checkpoint-{step}"
            log.info(f"Saving checkpoint to {checkpoint_dir}...")
            model.save_pretrained(checkpoint_dir)
    
    # Final metrics
    final_loss = current_loss
    improvement = initial_loss - final_loss
    elapsed_minutes = elapsed / 60
    
    log.info("=" * 60)
    log.info("TRAINING COMPLETE")
    log.info("=" * 60)
    log.info(f"Initial loss:    {initial_loss:.4f}")
    log.info(f"Final loss:      {final_loss:.4f}")
    log.info(f"Best loss:       {best_loss:.4f}")
    log.info(f"Improvement:     {improvement:.4f} nats")
    log.info(f"Training time:   {elapsed_minutes:.1f} minutes")
    log.info(f"Total tokens:    {total_tokens:,}")
    log.info("=" * 60)
    
    return model


def main():
    parser = argparse.ArgumentParser(description="Train challenger to beat new king")
    
    # Model
    parser.add_argument("--king-repo", default="conanedoAI/Teutonic-III-25", 
                       help="Current king model")
    parser.add_argument("--king-revision", default="cfb1d37bf7e8f23f999cfdffaa1840de663f20b8",
                       help="King model revision")
    parser.add_argument("--output-dir", default="/tmp/teutonic/challenger-enhanced",
                       help="Where to save the challenger")
    
    # Training - More aggressive
    parser.add_argument("--steps", type=int, default=10000, help="Training steps (more = better)")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size per GPU")
    parser.add_argument("--gradient-accumulation", type=int, default=8,
                       help="Gradient accumulation steps")
    parser.add_argument("--learning-rate", type=float, default=3e-5, 
                       help="Learning rate (slightly lower for fine-tuning strong model)")
    parser.add_argument("--warmup-steps", type=int, default=200, help="Warmup steps")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument("--max-grad-norm", type=float, default=1.0, help="Gradient clipping")
    
    # Data
    parser.add_argument("--sequences-file", type=str, default=None,
                       help="Path to pre-prepared sequences file (skips data loading)")
    parser.add_argument("--num-samples", type=int, default=100000,
                       help="Number of training sequences (more = better)")
    parser.add_argument("--seq-len", type=int, default=2048, help="Sequence length")
    
    # Logging
    parser.add_argument("--log-interval", type=int, default=50, help="Log every N steps")
    parser.add_argument("--checkpoint-interval", type=int, default=2000,
                       help="Save checkpoint every N steps")
    parser.add_argument("--no-gradient-checkpointing", action="store_true",
                       help="Disable gradient checkpointing for maximum speed (uses more memory)")
    
    args = parser.parse_args()
    
    # Invert the flag logic
    args.use_gradient_checkpointing = not args.no_gradient_checkpointing
    
    # Set PyTorch CUDA allocator config to reduce fragmentation
    import os
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    
    # Setup
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    log.info("=" * 60)
    log.info("ENHANCED TRAINING TO BEAT NEW KING")
    log.info("=" * 60)
    log.info(f"Current king:     {args.king_repo}")
    log.info(f"King revision:    {args.king_revision}")
    log.info(f"Output dir:       {args.output_dir}")
    log.info(f"Training steps:   {args.steps}")
    log.info(f"Batch size:       {args.batch_size}")
    log.info(f"Gradient accum:   {args.gradient_accumulation}")
    log.info(f"Effective batch:  {args.batch_size * args.gradient_accumulation}")
    log.info(f"Learning rate:    {args.learning_rate}")
    log.info(f"Num samples:      {args.num_samples}")
    log.info(f"Strategy:         Mixed datasets + longer training")
    log.info("=" * 60)
    
    # Step 1: Download current king
    log.info("STEP 1: DOWNLOADING CURRENT KING MODEL")
    log.info("-" * 60)
    model = AutoModelForCausalLM.from_pretrained(
        args.king_repo,
        revision=args.king_revision,
        torch_dtype=torch.bfloat16,
        device_map=None,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.king_repo,
        revision=args.king_revision
    )
    log.info(f"✅ Loaded {args.king_repo}")
    log.info(f"   Model size: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B parameters")
    log.info(f"   This is the STRONG king (avg loss ~5.9 nats)")
    
    # Step 2: Load enhanced training data
    log.info("\nSTEP 2: LOADING ENHANCED TRAINING DATA")
    log.info("-" * 60)
    
    if args.sequences_file:
        # Load pre-prepared sequences from disk (FAST!)
        log.info(f"Loading pre-prepared sequences from {args.sequences_file}")
        try:
            with open(args.sequences_file, 'rb') as f:
                data = pickle.load(f)
            sequences = data['sequences']
            log.info(f"✅ Loaded {len(sequences)} pre-prepared sequences")
            log.info(f"   Sequence length: {data.get('seq_len', 'unknown')}")
            log.info(f"   Tokenizer: {data.get('tokenizer', 'unknown')}")
            log.info(f"   ⚡ Saved ~10 minutes by using pre-prepared data!")
        except Exception as e:
            log.error(f"Failed to load sequences file: {e}")
            log.info("Falling back to downloading datasets...")
            sequences = load_mixed_data(tokenizer, args.num_samples, args.seq_len)
    else:
        # Download and prepare sequences (SLOW)
        log.info("Downloading and preparing sequences from scratch...")
        log.info("💡 TIP: Use prepare_sequences.py to save time on future runs!")
        sequences = load_mixed_data(tokenizer, args.num_samples, args.seq_len)
    
    if sequences is None:
        log.error("Failed to load training data!")
        return 1
    
    # Step 3: Train with enhanced strategy
    log.info("\nSTEP 3: TRAINING WITH ENHANCED STRATEGY")
    log.info("-" * 60)
    model = train_model(model, tokenizer, sequences, args)
    
    # Step 4: Verify sanity checks
    log.info("\nSTEP 4: VERIFYING WEIGHT SANITY")
    log.info("-" * 60)
    model = model.cpu()
    if not verify_weights_sanity(model):
        log.error("❌ Model failed weight sanity checks!")
        return 1
    
    # Step 5: Save final model
    log.info("\nSTEP 5: SAVING ENHANCED CHALLENGER")
    log.info("-" * 60)
    log.info(f"Saving to {output_dir}...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    log.info("✅ Enhanced challenger saved!")
    
    # Final instructions
    log.info("\n" + "=" * 60)
    log.info("NEXT STEPS:")
    log.info("=" * 60)
    log.info("1. Evaluate against current king:")
    log.info(f"   python3 evaluate_challenger.py \\")
    log.info(f"     --king-dir /tmp/teutonic/king-new \\")
    log.info(f"     --challenger-dir {output_dir} \\")
    log.info(f"     --num-sequences 1000")
    log.info("")
    log.info("2. If LCB > 0.01, submit to mainnet:")
    log.info(f"   export HF_TOKEN='your_token'")
    log.info(f"   python3 submit_mainnet.py \\")
    log.info(f"     --challenger-dir {output_dir} \\")
    log.info(f"     --hf-repo-base Ichiro1007 \\")
    log.info(f"     --no-dry-run")
    log.info("=" * 60)
    
    return 0


if __name__ == "__main__":
    exit(main())
