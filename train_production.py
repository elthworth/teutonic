#!/usr/bin/env python3
"""
Production training script - downloads real data from Hippius and trains properly.

This implements all the advanced techniques needed to beat the king:
- Real dataset from Hippius (335B tokens across 626 shards)
- 1000+ training steps
- Learning rate warmup + cosine decay
- Gradient accumulation
- Advanced optimization
"""
import argparse
import hashlib
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path

import boto3
import numpy as np
import torch
import torch.nn.functional as F
from botocore.config import Config as BotoConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from safetensors.torch import save_file, load_file

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("train_production")


class HippiusDataset:
    """Download and load training data from Hippius shards."""
    
    def __init__(self, num_shards=5, cache_dir="/tmp/teutonic/data"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Use direct HTTP access to Hippius
        self.base_url = "https://s3.hippius.com/teutonic-sn3"
        
        # Load manifest
        log.info("Loading dataset manifest...")
        manifest_path = self.cache_dir / "manifest.json"
        if manifest_path.exists():
            with open(manifest_path) as f:
                self.manifest = json.load(f)
        else:
            # Try to load from workspace
            workspace_manifest = Path("/root/workspace/teutonic/manifest.json")
            if workspace_manifest.exists():
                with open(workspace_manifest) as f:
                    self.manifest = json.load(f)
                # Cache it
                with open(manifest_path, 'w') as f:
                    json.dump(self.manifest, f)
            else:
                raise FileNotFoundError("manifest.json not found")
        
        log.info(f"Manifest loaded: {self.manifest['total_shards']} shards, {self.manifest['total_tokens']:,} tokens")
        
        # Select random shards
        self.num_shards = num_shards
        self.selected_shards = self._select_shards(num_shards)
        
    def _select_shards(self, num_shards):
        """Select random shards for training."""
        total = self.manifest['total_shards']
        # Use deterministic random seed for reproducibility
        rng = np.random.default_rng(42)
        indices = rng.choice(total, size=min(num_shards, total), replace=False)
        shards = [self.manifest['shards'][i] for i in indices]
        log.info(f"Selected {len(shards)} shards: {[s['key'].split('/')[-1] for s in shards]}")
        return shards
    
    def download_shard(self, shard_key):
        """Download a shard if not cached."""
        import requests
        
        shard_name = shard_key.split('/')[-1]
        local_path = self.cache_dir / shard_name
        
        if local_path.exists():
            log.info(f"Using cached shard: {shard_name}")
            return local_path
        
        log.info(f"Downloading shard: {shard_name}...")
        try:
            url = f"{self.base_url}/{shard_key}"
            response = requests.get(url, stream=True, timeout=300)
            response.raise_for_status()
            
            with open(local_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            log.info(f"Downloaded {shard_name} ({local_path.stat().st_size / (1024**3):.2f} GB)")
            return local_path
        except Exception as e:
            log.error(f"Failed to download {shard_key}: {e}")
            return None
    
    def load_tokens(self, max_tokens=10_000_000):
        """Load tokens from selected shards."""
        all_tokens = []
        total_loaded = 0
        
        for shard_info in self.selected_shards:
            if total_loaded >= max_tokens:
                break
                
            shard_path = self.download_shard(shard_info['key'])
            if shard_path is None:
                continue
            
            # Load numpy array
            try:
                tokens = np.load(shard_path, mmap_mode='r')
                # Take a subset
                to_take = min(len(tokens), max_tokens - total_loaded)
                all_tokens.append(tokens[:to_take])
                total_loaded += to_take
                log.info(f"Loaded {to_take:,} tokens from {shard_path.name} (total: {total_loaded:,})")
            except Exception as e:
                log.error(f"Failed to load {shard_path}: {e}")
                continue
        
        if not all_tokens:
            raise ValueError("No tokens loaded from shards")
        
        # Concatenate all tokens
        all_tokens = np.concatenate(all_tokens)
        log.info(f"Total tokens loaded: {len(all_tokens):,}")
        return all_tokens


def create_sequences(tokens, seq_len=2048, num_sequences=1000):
    """Create training sequences from token array."""
    sequences = []
    max_start = len(tokens) - seq_len
    
    if max_start <= 0:
        raise ValueError(f"Not enough tokens ({len(tokens)}) for seq_len {seq_len}")
    
    # Sample random starting positions
    rng = np.random.default_rng(42)
    starts = rng.integers(0, max_start, size=num_sequences)
    
    for start in starts:
        seq = tokens[start:start + seq_len]
        sequences.append(seq)
    
    return torch.LongTensor(sequences)


def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, min_lr_ratio=0.1):
    """Learning rate scheduler with warmup and cosine decay."""
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            # Linear warmup
            return float(current_step) / float(max(1, num_warmup_steps))
        # Cosine decay
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(min_lr_ratio, 0.5 * (1.0 + np.cos(np.pi * progress)))
    
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def compute_loss(model, input_ids, device):
    """Compute cross-entropy loss for a batch."""
    input_ids = input_ids.to(device)
    
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        outputs = model(input_ids, labels=input_ids)
        loss = outputs.loss
    
    return loss


def train_step(model, optimizer, scaler, input_ids, device, accumulation_steps=4):
    """Perform one training step with gradient accumulation and mixed precision."""
    model.train()
    
    batch_size = input_ids.shape[0]
    micro_batch_size = max(1, batch_size // accumulation_steps)
    
    total_loss = 0.0
    optimizer.zero_grad()
    
    for i in range(0, batch_size, micro_batch_size):
        micro_batch = input_ids[i:i + micro_batch_size].to(device)
        
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            loss = compute_loss(model, micro_batch, device)
            loss = loss / accumulation_steps
        
        scaler.scale(loss).backward()
        total_loss += loss.item()
    
    # Gradient clipping
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    
    scaler.step(optimizer)
    scaler.update()
    
    return total_loss * accumulation_steps


def train_production(
    king_dir,
    challenger_dir,
    num_shards=5,
    num_steps=1000,
    batch_size=16,
    seq_len=2048,
    lr=1e-5,
    warmup_steps=50,
    grad_accum=4,
    eval_every=100
):
    """Production training with real data."""
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Using device: {device}")
    
    # Download and load real data
    log.info("=" * 60)
    log.info("STEP 1: DOWNLOADING REAL DATA FROM HIPPIUS")
    log.info("=" * 60)
    dataset = HippiusDataset(num_shards=num_shards)
    
    # Load tokens (limit to avoid memory issues)
    tokens_per_step = batch_size * seq_len
    total_tokens_needed = tokens_per_step * num_steps * 2  # 2x for safety
    log.info(f"Loading {total_tokens_needed:,} tokens for training...")
    tokens = dataset.load_tokens(max_tokens=total_tokens_needed)
    
    # Create sequences
    num_sequences = num_steps * batch_size
    log.info(f"Creating {num_sequences} training sequences of length {seq_len}...")
    train_data = create_sequences(tokens, seq_len=seq_len, num_sequences=num_sequences)
    log.info(f"Training data ready: {train_data.shape}")
    
    # Load model
    log.info("=" * 60)
    log.info("STEP 2: LOADING MODEL AND SETTING UP TRAINING")
    log.info("=" * 60)
    log.info(f"Loading model from {king_dir}...")
    model = AutoModelForCausalLM.from_pretrained(
        king_dir,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True
    )
    model = model.to(device)
    model.train()
    
    tokenizer = AutoTokenizer.from_pretrained(king_dir, trust_remote_code=True)
    
    total_params = sum(p.numel() for p in model.parameters())
    log.info(f"Model loaded: {total_params/1e9:.2f}B parameters")
    
    # Freeze embeddings to focus training
    if hasattr(model.model, 'embed_tokens'):
        model.model.embed_tokens.requires_grad_(False)
        log.info("Froze embedding layer")
    
    # Setup optimizer with better hyperparameters
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=0.01,
        eps=1e-8
    )
    
    # Learning rate scheduler
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=num_steps,
        min_lr_ratio=0.1
    )
    
    # Gradient scaler for mixed precision
    scaler = torch.amp.GradScaler('cuda')
    
    # Evaluate initial loss
    log.info("Evaluating initial loss...")
    model.eval()
    with torch.no_grad():
        eval_batch = train_data[:batch_size]
        initial_loss = compute_loss(model, eval_batch, device).item()
    log.info(f"Initial loss: {initial_loss:.4f}")
    
    # Training loop
    log.info("=" * 60)
    log.info(f"STEP 3: TRAINING FOR {num_steps} STEPS")
    log.info(f"  Batch size: {batch_size}")
    log.info(f"  Learning rate: {lr}")
    log.info(f"  Warmup steps: {warmup_steps}")
    log.info(f"  Gradient accumulation: {grad_accum}")
    log.info("=" * 60)
    
    start_time = time.time()
    losses = []
    
    for step in range(num_steps):
        # Get batch
        idx = (step * batch_size) % len(train_data)
        batch = train_data[idx:idx + batch_size]
        
        if len(batch) < batch_size:
            # Wrap around if needed
            batch = train_data[:batch_size]
        
        # Train
        loss = train_step(model, optimizer, scaler, batch, device, accumulation_steps=grad_accum)
        scheduler.step()
        losses.append(loss)
        
        # Logging
        if (step + 1) % 10 == 0 or step == 0:
            elapsed = time.time() - start_time
            current_lr = scheduler.get_last_lr()[0]
            avg_loss = np.mean(losses[-10:])
            log.info(f"Step {step+1}/{num_steps} | Loss: {loss:.4f} (avg: {avg_loss:.4f}) | "
                    f"LR: {current_lr:.2e} | Time: {elapsed:.1f}s")
        
        # Evaluation checkpoint
        if (step + 1) % eval_every == 0:
            model.eval()
            with torch.no_grad():
                eval_loss = compute_loss(model, train_data[:batch_size], device).item()
            improvement = initial_loss - eval_loss
            log.info(f"  → Checkpoint eval: {eval_loss:.4f} (improved by {improvement:.4f})")
            model.train()
    
    # Final evaluation
    model.eval()
    with torch.no_grad():
        final_loss = compute_loss(model, train_data[:batch_size], device).item()
    
    total_improvement = initial_loss - final_loss
    elapsed_total = time.time() - start_time
    
    log.info("=" * 60)
    log.info("TRAINING COMPLETE")
    log.info("=" * 60)
    log.info(f"Initial loss:  {initial_loss:.4f}")
    log.info(f"Final loss:    {final_loss:.4f}")
    log.info(f"Improvement:   {total_improvement:.4f} nats")
    log.info(f"Time:          {elapsed_total:.1f}s ({elapsed_total/60:.1f} minutes)")
    log.info(f"Steps/second:  {num_steps/elapsed_total:.2f}")
    log.info("=" * 60)
    
    # Save model
    log.info(f"Saving challenger to {challenger_dir}...")
    os.makedirs(challenger_dir, exist_ok=True)
    
    model.save_pretrained(challenger_dir, safe_serialization=True)
    tokenizer.save_pretrained(challenger_dir)
    
    # Copy config files
    for file in ['config.json', 'generation_config.json']:
        src = Path(king_dir) / file
        if src.exists():
            shutil.copy(src, Path(challenger_dir) / file)
    
    log.info("Model saved successfully!")
    
    return {
        'initial_loss': initial_loss,
        'final_loss': final_loss,
        'improvement': total_improvement,
        'steps': num_steps,
        'elapsed_time': elapsed_total,
        'final_lr': scheduler.get_last_lr()[0],
    }


def main():
    parser = argparse.ArgumentParser(description="Production training with real data")
    parser.add_argument("--king-dir", default="/tmp/teutonic/king", help="King model directory")
    parser.add_argument("--challenger-dir", default="/tmp/teutonic/challenger-prod", help="Output directory")
    parser.add_argument("--num-shards", type=int, default=5, help="Number of dataset shards to use")
    parser.add_argument("--steps", type=int, default=1000, help="Number of training steps")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--seq-len", type=int, default=2048, help="Sequence length")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate")
    parser.add_argument("--warmup-steps", type=int, default=50, help="Warmup steps")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--eval-every", type=int, default=100, help="Eval checkpoint frequency")
    args = parser.parse_args()
    
    if not os.path.exists(args.king_dir):
        log.error(f"King directory not found: {args.king_dir}")
        sys.exit(1)
    
    results = train_production(
        args.king_dir,
        args.challenger_dir,
        num_shards=args.num_shards,
        num_steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        grad_accum=args.grad_accum,
        eval_every=args.eval_every
    )
    
    log.info("\nFinal Results:")
    log.info(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
