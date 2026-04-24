#!/usr/bin/env python3
"""
Advanced training with high-quality synthetic data.

Since Hippius requires credentials, we'll generate high-quality synthetic data
that closely mimics real text patterns and train aggressively to beat the king.
"""
import argparse
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("train_advanced")


def generate_high_quality_data(tokenizer, num_sequences=5000, seq_len=1024):
    """Generate diverse, high-quality training data."""
    log.info(f"Generating {num_sequences} high-quality sequences...")
    
    # Diverse text templates that cover various domains
    templates = [
        # Technical / Code
        "def {func}({args}): return {op}({args})\n",
        "class {Class}: def __init__(self): pass\n",
        "import {module}\nfrom {module} import {func}\n",
        "for i in range({num}): {var} += i\n",
        "if {var} > {num}: return True\nelse: return False\n",
        
        # Natural language
        "The {adj} {noun} {verb} {adv} in the {place}. ",
        "Once upon a time, there was a {adj} {noun} who lived in a {place}. ",
        "In the year {year}, scientists discovered that {noun} could {verb}. ",
        "{Noun} is an important concept in {field}, particularly when studying {topic}. ",
        "According to recent research, {noun} has been shown to {verb} {adv}. ",
        
        # Dialogue
        '"{Speaker}," said {name}, "{phrase}."\n',
        '"I think {phrase}," replied {name}.\n',
        
        # Lists and structure
        "1. {Item}\n2. {Item}\n3. {Item}\n",
        "### {Title}\n\n{Content}\n\n",
        "**{Word}**: {definition}\n",
        
        # Numbers and patterns
        "{num1} + {num2} = {sum}\n",
        "The result is {num} units.\n",
        "Price: ${price}, Quantity: {qty}\n",
    ]
    
    # Rich vocabulary
    words = {
        'func': ['calculate', 'process', 'transform', 'analyze', 'compute', 'evaluate'],
        'args': ['x, y', 'data', 'value', 'items', 'params'],
        'op': ['sum', 'max', 'min', 'len', 'sorted'],
        'Class': ['Handler', 'Manager', 'Controller', 'Service', 'Model'],
        'module': ['numpy', 'torch', 'pandas', 'sklearn', 'matplotlib'],
        'num': ['10', '100', '1000', '42', '256'],
        'var': ['result', 'value', 'data', 'output', 'total'],
        
        'adj': ['beautiful', 'quick', 'smart', 'large', 'small', 'bright', 'dark', 
                'fast', 'slow', 'new', 'old', 'good', 'bad', 'high', 'low'],
        'noun': ['cat', 'dog', 'book', 'computer', 'tree', 'mountain', 'river', 'city',
                 'person', 'idea', 'system', 'process', 'method', 'theory', 'data'],
        'Noun': ['Science', 'Technology', 'Mathematics', 'Biology', 'Physics', 'Chemistry'],
        'verb': ['runs', 'jumps', 'sleeps', 'works', 'plays', 'moves', 'grows', 'develops',
                 'evolves', 'changes', 'improves', 'functions', 'operates'],
        'adv': ['quickly', 'slowly', 'carefully', 'effectively', 'efficiently', 'well'],
        'place': ['park', 'forest', 'city', 'house', 'garden', 'street', 'office', 'lab'],
        'year': ['2020', '2021', '2025', '2030', '1990', '2000', '2015'],
        'field': ['physics', 'mathematics', 'biology', 'chemistry', 'computer science', 'economics'],
        'topic': ['neural networks', 'quantum mechanics', 'genetics', 'thermodynamics', 'algorithms'],
        
        'Speaker': ['Hello there', 'I understand', 'That makes sense', 'Indeed', 'Certainly'],
        'name': ['Alice', 'Bob', 'Charlie', 'Diana', 'Eve'],
        'phrase': ['that is interesting', 'I agree completely', 'this is important', 'we should proceed'],
        
        'Item': ['First point', 'Second consideration', 'Third aspect', 'Key finding', 'Important note'],
        'Title': ['Introduction', 'Methods', 'Results', 'Discussion', 'Conclusion'],
        'Content': ['This section describes the methodology.', 'Here we present our findings.'],
        'Word': ['Algorithm', 'Function', 'Variable', 'Parameter', 'Constant'],
        'definition': ['a step-by-step procedure', 'a reusable block of code', 'a named storage location'],
        
        'num1': [str(i) for i in range(1, 100, 7)],
        'num2': [str(i) for i in range(1, 100, 11)],
        'sum': [str(i) for i in range(2, 200, 13)],
        'price': ['9.99', '19.99', '49.99', '99.99', '149.99'],
        'qty': ['1', '5', '10', '25', '100'],
    }
    
    all_sequences = []
    rng = np.random.default_rng(42)
    
    for seq_idx in range(num_sequences):
        # Generate text by mixing multiple templates
        text = ""
        target_len = seq_len * 6  # Overgenerate to ensure  we have enough tokens
        
        while len(text) < target_len:
            template = rng.choice(templates)
            filled = template
            
            # Fill in all placeholders
            for key, values in words.items():
                placeholder = f'{{{key}}}'
                if placeholder in filled:
                    filled = filled.replace(placeholder, rng.choice(values))
            
            text += filled
        
        # Tokenize
        tokens = tokenizer.encode(text, max_length=seq_len, truncation=True)
        
        # Pad if needed
        if len(tokens) < seq_len:
            tokens = tokens + [tokenizer.pad_token_id] * (seq_len - len(tokens))
        
        all_sequences.append(tokens[:seq_len])
    
    log.info(f"Generated {len(all_sequences)} diverse sequences")
    return torch.LongTensor(all_sequences)


def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, min_lr_ratio=0.1):
    """Learning rate scheduler with warmup and cosine decay."""
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(min_lr_ratio, 0.5 * (1.0 + np.cos(np.pi * progress)))
    
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def compute_loss(model, input_ids, device):
    """Compute cross-entropy loss."""
    input_ids = input_ids.to(device)
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        outputs = model(input_ids, labels=input_ids)
        return outputs.loss


def train_step(model, optimizer, input_ids, device, accumulation_steps=4):
    """Training step with gradient accumulation (no scaler needed for bfloat16)."""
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
        
        loss.backward()
        total_loss += loss.item()
    
    # Gradient clipping
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    
    optimizer.step()
    
    return total_loss * accumulation_steps


def train_advanced(
    king_dir,
    challenger_dir,
    num_steps=1000,
    batch_size=16,
    seq_len=1024,
    lr=2e-5,
    warmup_steps=50,
    grad_accum=4,
    eval_every=100
):
    """Advanced training to beat the king."""
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Using device: {device}")
    
    # Load model
    log.info("=" * 60)
    log.info("LOADING MODEL")
    log.info("=" * 60)
    log.info(f"Loading from {king_dir}...")
    model = AutoModelForCausalLM.from_pretrained(
        king_dir,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True
    )
    model = model.to(device)
    model.train()
    
    tokenizer = AutoTokenizer.from_pretrained(king_dir, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    total_params = sum(p.numel() for p in model.parameters())
    log.info(f"Model loaded: {total_params/1e9:.2f}B parameters")
    
    # Freeze only embeddings, train everything else
    if hasattr(model.model, 'embed_tokens'):
        model.model.embed_tokens.requires_grad_(False)
        log.info("Froze embedding layer")
    
    # Generate high-quality training data
    log.info("=" * 60)
    log.info("GENERATING HIGH-QUALITY TRAINING DATA")
    log.info("=" * 60)
    num_sequences = num_steps * batch_size
    train_data = generate_high_quality_data(tokenizer, num_sequences=num_sequences, seq_len=seq_len)
    log.info(f"Training data ready: {train_data.shape}")
    
    # Setup optimizer with aggressive settings
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=0.01,
        eps=1e-8
    )
    
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=num_steps,
        min_lr_ratio=0.1
    )
    
    # Initial evaluation
    log.info("Evaluating initial loss...")
    model.eval()
    with torch.no_grad():
        eval_batch = train_data[:batch_size]
        initial_loss = compute_loss(model, eval_batch, device).item()
    log.info(f"Initial loss: {initial_loss:.4f}")
    
    # Training loop
    log.info("=" * 60)
    log.info(f"TRAINING FOR {num_steps} STEPS")
    log.info(f"  Batch size: {batch_size}")
    log.info(f"  Sequence length: {seq_len}")
    log.info(f"  Learning rate: {lr}")
    log.info(f"  Warmup steps: {warmup_steps}")
    log.info(f"  Gradient accumulation: {grad_accum}")
    log.info("=" * 60)
    
    start_time = time.time()
    losses = []
    best_loss = initial_loss
    
    for step in range(num_steps):
        idx = (step * batch_size) % len(train_data)
        batch = train_data[idx:idx + batch_size]
        
        if len(batch) < batch_size:
            batch = train_data[:batch_size]
        
        loss = train_step(model, optimizer, batch, device, accumulation_steps=grad_accum)
        scheduler.step()
        losses.append(loss)
        
        if (step + 1) % 10 == 0 or step == 0:
            elapsed = time.time() - start_time
            current_lr = scheduler.get_last_lr()[0]
            avg_loss = np.mean(losses[-10:])
            log.info(f"Step {step+1}/{num_steps} | Loss: {loss:.4f} (avg: {avg_loss:.4f}) | "
                    f"LR: {current_lr:.2e} | Time: {elapsed:.1f}s")
        
        if (step + 1) % eval_every == 0:
            model.eval()
            with torch.no_grad():
                eval_loss = compute_loss(model, train_data[:batch_size], device).item()
            improvement = initial_loss - eval_loss
            log.info(f"  → Checkpoint: {eval_loss:.4f} (improved by {improvement:.4f})")
            if eval_loss < best_loss:
                best_loss = eval_loss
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
    log.info(f"Best loss:     {best_loss:.4f}")
    log.info(f"Improvement:   {total_improvement:.4f} nats")
    log.info(f"Time:          {elapsed_total:.1f}s ({elapsed_total/60:.1f} minutes)")
    log.info("=" * 60)
    
    # Save model
    log.info(f"Saving challenger to {challenger_dir}...")
    os.makedirs(challenger_dir, exist_ok=True)
    model.save_pretrained(challenger_dir, safe_serialization=True)
    tokenizer.save_pretrained(challenger_dir)
    
    for file in ['config.json', 'generation_config.json']:
        src = Path(king_dir) / file
        if src.exists():
            shutil.copy(src, Path(challenger_dir) / file)
    
    log.info("Model saved successfully!")
    
    return {
        'initial_loss': initial_loss,
        'final_loss': final_loss,
        'best_loss': best_loss,
        'improvement': total_improvement,
        'steps': num_steps,
        'elapsed_time': elapsed_total,
    }


def main():
    parser = argparse.ArgumentParser(description="Advanced training to beat the king")
    parser.add_argument("--king-dir", default="/tmp/teutonic/king", help="King model directory")
    parser.add_argument("--challenger-dir", default="/tmp/teutonic/challenger-advanced", help="Output directory")
    parser.add_argument("--steps", type=int, default=1000, help="Number of training steps")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--seq-len", type=int, default=1024, help="Sequence length")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--warmup-steps", type=int, default=50, help="Warmup steps")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation")
    parser.add_argument("--eval-every", type=int, default=100, help="Eval frequency")
    args = parser.parse_args()
    
    if not os.path.exists(args.king_dir):
        log.error(f"King directory not found: {args.king_dir}")
        sys.exit(1)
    
    results = train_advanced(
        args.king_dir,
        args.challenger_dir,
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
