#!/usr/bin/env python3
"""
Production training script - uses FineWeb dataset (high-quality web text).

This script:
1. Downloads the current king model
2. Loads FineWeb dataset (15T tokens, high quality)
3. Trains with robust hyperparameters
4. Ensures all weight sanity checks pass
5. Saves a challenger ready for submission

Usage:
    python3 train_production_fineweb.py --steps 2000 --output-dir /tmp/teutonic/challenger-fineweb
"""
import argparse
import logging
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("train_production")


def verify_weights_sanity(model):
    """Verify model passes all validator sanity checks."""
    log.info("Running weight sanity checks...")
    
    issues = []
    for name, param in model.named_parameters():
        data = param.data
        
        # Check for non-finite values
        if not torch.isfinite(data).all():
            issues.append(f"Non-finite values in {name}")
            continue
        
        # Check absolute value bounds
        max_abs = data.abs().max().item()
        mean_abs = data.abs().mean().item()
        std = data.std().item()
        
        if max_abs > 5000:
            issues.append(f"{name}: max_abs={max_abs:.2f} > 5000")
        if mean_abs > 1000:
            issues.append(f"{name}: mean_abs={mean_abs:.2f} > 1000")
        if std > 1000:
            issues.append(f"{name}: std={std:.2f} > 1000")
        
        # Check RMSNorm tensors
        if 'norm' in name.lower() and 'weight' in name:
            if max_abs > 10.0:
                issues.append(f"{name}: norm max_abs={max_abs:.2f} > 10.0")
            if mean_abs > 2.0:
                issues.append(f"{name}: norm mean_abs={mean_abs:.2f} > 2.0")
            if std > 1.0:
                issues.append(f"{name}: norm std={std:.2f} > 1.0")
        
        # Check projection tensors (anti-reparameterization)
        if any(proj in name for proj in ['q_proj', 'k_proj', 'v_proj', 'o_proj', 
                                          'gate_proj', 'up_proj', 'down_proj']):
            if mean_abs < 1e-4:
                issues.append(f"{name}: proj mean_abs={mean_abs:.6f} < 1e-4 (reparameterization risk!)")
    
    if issues:
        log.error("❌ Weight sanity check FAILED:")
        for issue in issues:
            log.error(f"  {issue}")
        return False
    else:
        log.info("✅ All weight sanity checks passed")
        return True


def load_fineweb_data(tokenizer, num_samples=50000, seq_len=2048):
    """Load and tokenize FineWeb dataset."""
    log.info("Loading FineWeb dataset...")
    log.info("  This may take a few minutes for first-time download...")
    
    # Load FineWeb sample (10BT = 10 billion tokens)
    dataset = load_dataset(
        "HuggingFaceFW/fineweb",
        name="sample-10BT",
        split="train",
        streaming=True
    )
    
    log.info("Tokenizing and preparing sequences...")
    sequences = []
    buffer = []
    
    for i, example in enumerate(dataset):
        if i % 1000 == 0 and i > 0:
            log.info(f"  Processed {i} documents, collected {len(sequences)} sequences...")
        
        if len(sequences) >= num_samples:
            break
        
        # Tokenize the text
        tokens = tokenizer.encode(example['text'], add_special_tokens=False)
        buffer.extend(tokens)
        
        # Pack into sequences
        while len(buffer) >= seq_len:
            sequences.append(buffer[:seq_len])
            buffer = buffer[seq_len:]
    
    log.info(f"✅ Prepared {len(sequences)} sequences of length {seq_len}")
    return sequences


def train_model(model, tokenizer, sequences, args):
    """Train the model on prepared data."""
    log.info("=" * 60)
    log.info("STARTING TRAINING")
    log.info("=" * 60)
    
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()
    
    # Optimizer with weight decay
    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=args.weight_decay
    )
    
    # Learning rate schedule  
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=args.steps - args.warmup_steps,
        eta_min=args.learning_rate * 0.1
    )
    
    # Training loop
    start_time = time.time()
    total_tokens = 0
    initial_loss = None
    
    for step in range(args.steps):
        # Get batch
        batch_idx = torch.randint(0, len(sequences), (args.batch_size,))
        batch_sequences = [sequences[i] for i in batch_idx]
        
        # Convert to tensors
        input_ids = torch.tensor(batch_sequences, dtype=torch.long, device=device)
        
        # Forward pass with gradient accumulation
        total_loss = 0.0
        optimizer.zero_grad()
        
        for micro_step in range(args.gradient_accumulation):
            # Get micro-batch
            start_idx = micro_step * (args.batch_size // args.gradient_accumulation)
            end_idx = start_idx + (args.batch_size // args.gradient_accumulation)
            micro_input_ids = input_ids[start_idx:end_idx]
            
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                outputs = model(micro_input_ids, labels=micro_input_ids)
                loss = outputs.loss / args.gradient_accumulation
            
            loss.backward()
            total_loss += loss.item()
        
        # Clip gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        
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
        
        total_tokens += args.batch_size * 2048
        elapsed = time.time() - start_time
        tokens_per_sec = total_tokens / elapsed if elapsed > 0 else 0
        
        # Log progress
        if step % args.log_interval == 0 or step == args.steps - 1:
            current_lr = optimizer.param_groups[0]['lr']
            log.info(
                f"Step {step:4d}/{args.steps} | "
                f"Loss: {current_loss:.4f} | "
                f"LR: {current_lr:.2e} | "
                f"Tokens/s: {tokens_per_sec:.0f} | "
                f"Time: {elapsed:.0f}s"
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
    log.info(f"Improvement:     {improvement:.4f} nats")
    log.info(f"Training time:   {elapsed_minutes:.1f} minutes")
    log.info(f"Total tokens:    {total_tokens:,}")
    log.info("=" * 60)
    
    return model


def main():
    parser = argparse.ArgumentParser(description="Train challenger on FineWeb dataset")
    
    # Model
    parser.add_argument("--king-repo", default="unconst/Teutonic-III", 
                       help="King model to download and fine-tune")
    parser.add_argument("--output-dir", default="/tmp/teutonic/challenger-fineweb",
                       help="Where to save the challenger")
    
    # Training
    parser.add_argument("--steps", type=int, default=2000, help="Training steps")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size per GPU")
    parser.add_argument("--gradient-accumulation", type=int, default=8,
                       help="Gradient accumulation steps")
    parser.add_argument("--learning-rate", type=float, default=5e-5, help="Learning rate")
    parser.add_argument("--warmup-steps", type=int, default=100, help="Warmup steps")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument("--max-grad-norm", type=float, default=1.0, help="Gradient clipping")
    
    # Data
    parser.add_argument("--num-samples", type=int, default=50000,
                       help="Number of training sequences")
    parser.add_argument("--seq-len", type=int, default=2048, help="Sequence length")
    
    # Logging
    parser.add_argument("--log-interval", type=int, default=10, help="Log every N steps")
    parser.add_argument("--checkpoint-interval", type=int, default=500,
                       help="Save checkpoint every N steps (0 to disable)")
    
    args = parser.parse_args()
    
    # Setup
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    log.info("=" * 60)
    log.info("PRODUCTION TRAINING - FINEWEB DATASET")
    log.info("=" * 60)
    log.info(f"King repo:        {args.king_repo}")
    log.info(f"Output dir:       {args.output_dir}")
    log.info(f"Training steps:   {args.steps}")
    log.info(f"Batch size:       {args.batch_size}")
    log.info(f"Gradient accum:   {args.gradient_accumulation}")
    log.info(f"Effective batch:  {args.batch_size * args.gradient_accumulation}")
    log.info(f"Learning rate:    {args.learning_rate}")
    log.info(f"Num samples:      {args.num_samples}")
    log.info("=" * 60)
    
    # Step 1: Download king model
    log.info("STEP 1: DOWNLOADING KING MODEL")
    log.info("-" * 60)
    model = AutoModelForCausalLM.from_pretrained(
        args.king_repo,
        torch_dtype=torch.bfloat16,
        device_map=None,  # Load to CPU first
    )
    tokenizer = AutoTokenizer.from_pretrained(args.king_repo)
    log.info(f"✅ Loaded {args.king_repo}")
    log.info(f"   Model size: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B parameters")
    
    # Step 2: Load training data
    log.info("\nSTEP 2: LOADING FINEWEB DATASET")
    log.info("-" * 60)
    sequences = load_fineweb_data(tokenizer, args.num_samples, args.seq_len)
    
    # Step 3: Train
    log.info("\nSTEP 3: TRAINING")
    log.info("-" * 60)
    model = train_model(model, tokenizer, sequences, args)
    
    # Step 4: Verify sanity checks
    log.info("\nSTEP 4: VERIFYING WEIGHT SANITY")
    log.info("-" * 60)
    model = model.cpu()  # Move to CPU for checks
    if not verify_weights_sanity(model):
        log.error("❌ Model failed weight sanity checks!")
        log.error("   This submission would be REJECTED by validators.")
        log.error("   Try reducing learning rate or training steps.")
        return 1
    
    # Step 5: Save final model
    log.info("\nSTEP 5: SAVING CHALLENGER")
    log.info("-" * 60)
    log.info(f"Saving to {output_dir}...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    log.info("✅ Challenger saved successfully!")
    
    # Final instructions
    log.info("\n" + "=" * 60)
    log.info("SUCCESS! Next steps:")
    log.info("=" * 60)
    log.info("1. Evaluate locally:")
    log.info(f"   python3 evaluate_challenger.py --challenger-dir {output_dir}")
    log.info("")
    log.info("2. If LCB > 0.01, submit to mainnet:")
    log.info(f"   export HF_TOKEN='your_token'")
    log.info(f"   python3 submit_mainnet.py --challenger-dir {output_dir} --hf-repo-base Ichiro1007 --no-dry-run")
    log.info("=" * 60)
    
    return 0


if __name__ == "__main__":
    exit(main())
