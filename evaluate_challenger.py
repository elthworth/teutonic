#!/usr/bin/env python3
"""
Local evaluation script to compare challenger vs king.

This mimics the validator's evaluation methodology:
- Paired cross-entropy test
- Bootstrap lower confidence bound
- Same statistical parameters (alpha=0.001, delta=0.01)
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("evaluate")


def generate_eval_data(tokenizer, num_sequences=200, seq_len=512):
    """Generate evaluation sequences similar to what validator uses."""
    log.info(f"Generating {num_sequences} eval sequences of length {seq_len}...")
    
    # Use diverse patterns for more realistic evaluation
    samples = []
    
    # Mix of different content types
    templates = [
        "The {adj} {noun} {verb} in the {place}. ",
        "Once upon a time, there was a {adj} {noun}. ",
        "In the year {year}, scientists discovered {noun}. ",
        "{noun} is a {adj} concept in {field}. ",
    ]
    
    words = {
        'adj': ['beautiful', 'quick', 'smart', 'large', 'small', 'red', 'blue', 'fast', 'slow'],
        'noun': ['cat', 'dog', 'book', 'computer', 'tree', 'mountain', 'river', 'city'],
        'verb': ['runs', 'jumps', 'sleeps', 'works', 'plays', 'moves', 'grows'],
        'place': ['park', 'forest', 'city', 'house', 'garden', 'street'],
        'year': ['2020', '2021', '2025', '2030', '1990', '2000'],
        'field': ['physics', 'mathematics', 'biology', 'chemistry', 'computer science'],
    }
    
    for _ in range(num_sequences):
        template = np.random.choice(templates)
        text = ""
        for _ in range(seq_len // 20):  # Enough repetitions to fill sequence
            filled = template
            for key, values in words.items():
                if f'{{{key}}}' in filled:
                    filled = filled.replace(f'{{{key}}}', np.random.choice(values))
            text += filled
        
        tokens = tokenizer.encode(text, max_length=seq_len, truncation=True)
        if len(tokens) < seq_len:
            tokens = tokens + [tokenizer.pad_token_id] * (seq_len - len(tokens))
        
        samples.append(tokens[:seq_len])
    
    return torch.LongTensor(samples)


@torch.no_grad()
def compute_sequence_losses(model, sequences, device, batch_size=4):
    """Compute per-sequence per-token losses."""
    model.eval()
    all_losses = []
    
    for i in range(0, len(sequences), batch_size):
        batch = sequences[i:i + batch_size].to(device)
        
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            outputs = model(batch, labels=batch)
            # Get per-sequence loss (mean across tokens)
            loss = outputs.loss
            
        # For each sequence in batch, compute mean per-token loss
        logits = outputs.logits
        batch_losses = []
        for j in range(batch.shape[0]):
            seq_logits = logits[j, :-1, :]  # All but last position
            seq_labels = batch[j, 1:]  # All but first position
            
            # Compute cross-entropy per token
            seq_loss = F.cross_entropy(
                seq_logits.reshape(-1, seq_logits.shape[-1]),
                seq_labels.reshape(-1),
                reduction='mean'
            )
            batch_losses.append(seq_loss.item())
        
        all_losses.extend(batch_losses)
    
    return np.array(all_losses)


def bootstrap_test(king_losses, challenger_losses, alpha=0.001, delta=0.01, n_bootstrap=10000):
    """
    Perform paired bootstrap test.
    
    Returns:
        dict with verdict, mu_hat, lcb, and other stats
    """
    # Compute paired differences (positive = challenger is better)
    differences = king_losses - challenger_losses
    mu_hat = float(differences.mean())
    
    # Bootstrap resampling
    rng = np.random.default_rng(42)
    boot_means = np.empty(n_bootstrap)
    
    for b in range(n_bootstrap):
        idx = rng.integers(0, len(differences), size=len(differences))
        boot_means[b] = differences[idx].mean()
    
    # Lower confidence bound at alpha quantile
    lcb = float(np.quantile(boot_means, alpha))
    
    # Accept if lcb > delta
    accepted = lcb > delta
    verdict = "challenger" if accepted else "king"
    
    return {
        'accepted': accepted,
        'verdict': verdict,
        'mu_hat': mu_hat,
        'lcb': lcb,
        'delta': delta,
        'alpha': alpha,
        'avg_king_loss': float(king_losses.mean()),
        'avg_challenger_loss': float(challenger_losses.mean()),
        'n_sequences': len(differences),
    }


def evaluate_models(king_dir, challenger_dir, num_sequences=200, seq_len=512):
    """Evaluate king vs challenger."""
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Using device: {device}")
    
    # Load tokenizer
    log.info("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(king_dir, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    # Generate evaluation data
    eval_sequences = generate_eval_data(tokenizer, num_sequences, seq_len)
    log.info(f"Generated {len(eval_sequences)} sequences for evaluation")
    
    # Load king
    log.info(f"Loading king from {king_dir}...")
    king = AutoModelForCausalLM.from_pretrained(
        king_dir,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True
    ).to(device)
    log.info("King loaded")
    
    # Compute king losses
    log.info("Computing king losses...")
    t0 = time.time()
    king_losses = compute_sequence_losses(king, eval_sequences, device)
    king_time = time.time() - t0
    log.info(f"King losses computed in {king_time:.1f}s, avg={king_losses.mean():.4f}")
    
    # Free king memory
    del king
    torch.cuda.empty_cache()
    
    # Load challenger
    log.info(f"Loading challenger from {challenger_dir}...")
    challenger = AutoModelForCausalLM.from_pretrained(
        challenger_dir,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True
    ).to(device)
    log.info("Challenger loaded")
    
    # Compute challenger losses
    log.info("Computing challenger losses...")
    t0 = time.time()
    challenger_losses = compute_sequence_losses(challenger, eval_sequences, device)
    challenger_time = time.time() - t0
    log.info(f"Challenger losses computed in {challenger_time:.1f}s, avg={challenger_losses.mean():.4f}")
    
    # Free challenger memory
    del challenger
    torch.cuda.empty_cache()
    
    # Run bootstrap test
    log.info("Running bootstrap test...")
    verdict = bootstrap_test(king_losses, challenger_losses)
    
    return verdict


def main():
    parser = argparse.ArgumentParser(description="Evaluate challenger vs king")
    parser.add_argument("--king-dir", default="/tmp/teutonic/king", help="King model directory")
    parser.add_argument("--challenger-dir", default="/tmp/teutonic/challenger", help="Challenger directory")
    parser.add_argument("--num-sequences", type=int, default=200, help="Number of eval sequences")
    parser.add_argument("--seq-len", type=int, default=512, help="Sequence length")
    args = parser.parse_args()
    
    if not Path(args.king_dir).exists():
        log.error(f"King directory not found: {args.king_dir}")
        sys.exit(1)
    
    if not Path(args.challenger_dir).exists():
        log.error(f"Challenger directory not found: {args.challenger_dir}")
        sys.exit(1)
    
    verdict = evaluate_models(
        args.king_dir,
        args.challenger_dir,
        num_sequences=args.num_sequences,
        seq_len=args.seq_len
    )
    
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(json.dumps(verdict, indent=2))
    print("="*60)
    
    if verdict['accepted']:
        print(f"\n✓ CHALLENGER WINS! (improvement: {verdict['mu_hat']:.6f} nats)")
        print(f"  LCB ({verdict['alpha']*100:.1f}% conf): {verdict['lcb']:.6f} > delta ({verdict['delta']})")
    else:
        print(f"\n✗ KING REMAINS (challenger improvement: {verdict['mu_hat']:.6f} nats)")
        print(f"  LCB ({verdict['alpha']*100:.1f}% conf): {verdict['lcb']:.6f} ≤ delta ({verdict['delta']})")
    print()


if __name__ == "__main__":
    main()
