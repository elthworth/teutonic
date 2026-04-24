# Training Plan - Creating a Strong Challenger

## Analysis Summary

### Evaluation Dataset (from DESIGN.md and dashboard analysis)
**Hippius Shards** - stored at https://s3.hippius.com/teutonic-sn3
- Originally from large pretraining datasets:
  - **uonlp/CulturaX** (6.3T tokens, 167 languages, English-first)
  - **nvidia/Nemotron-CC-v2** (10.3TB, cleaned Common Crawl)
- Evaluation uses 20,000 sequences × 2048 tokens
- Shard selection randomized per submission: `blake2b(block_hash || hotkey) mod n_shards`

### Critical Rejection Patterns from Dashboard

**ERROR #1: hf_metadata_error (404)** ❌
- Cause: Repository not found or private
- Examples: webvlada2024/Teutonic-III-0003, seed429/Teutonic-III-4
- **SOLUTION**: Repo MUST be PUBLIC and exist ✅

**ERROR #2: verdict="king" (most common)** ❌
- Cause: Challenger loses to king (negative mu_hat < delta)
- Most losses: -0.5 to -2 nats
- **SOLUTION**: Must beat king by LCB > 0.01 nats ✅

**ERROR #3: eval_error** ❌
- Cause: Network timeouts, server errors (temporary)
- Cannot prevent, but can retry

### Successful Submissions (accepted=true)
1. **eval-0076**: mu_hat=1.357 nats (135x threshold!)
2. **eval-0043**: mu_hat=0.171 nats (17x threshold)
3. **eval-0037**: mu_hat=0.421 nats (42x threshold)
4. **eval-0028**: mu_hat=1.493 nats (149x threshold!)
5. **eval-0015**: mu_hat=5.551 nats (555x threshold!!)

**Current King**: unconst/Teutonic-III (avg_loss ~3.9 nats)

---

## Recommended Training Strategy

### Option 1: High-Quality Public Datasets (RECOMMENDED)
Best datasets for training that match Hippius distribution:

1. **HuggingFaceFW/fineweb** (15T tokens, high quality web text)
   - Clean, deduplicated CommonCrawl
   - Excellent for pretraining
   - Publicly accessible

2. **HuggingFaceFW/fineweb-edu** (1.3T tokens, educational content)
   - Higher quality subset
   - Better for smaller training runs

3. **allenai/c4** (364GB, Colossal Clean Crawled Corpus)
   - High-quality web text
   - Good English coverage

4. **HuggingFaceTB/cosmopedia** (25B tokens, synthetic educational)
   - High-quality educational content
   - Good for improving reasoning

### Option 2: Data Mix Strategy (BEST)
Combine multiple sources for diversity:
- 60% FineWeb
- 20% C4  
- 10% Cosmopedia
- 10% Stack/code data (if available)

---

## Training Configuration Requirements

### Model Integrity Checks (from validator.py)
Your challenger MUST pass these checks:

#### 1. Config Match (CRITICAL)
```python
CONFIG_MATCH_KEYS = [
    "vocab_size",           # Must be 262144
    "hidden_size",          # Must be 2560
    "num_hidden_layers",    # Must be 18
    "num_attention_heads",  # Must be 16
    "num_key_value_heads",  # Must be 4
    "intermediate_size",    # Must be 15360
    "head_dim",            # Must be 160
    "hidden_activation",   # Must match king
]
```

#### 2. Weight Sanity Checks
**Offline checks (validator downloads first):**
- No NaN/Inf values in any tensor
- `max_abs <= 5000` for all tensors
- `mean_abs <= 1000` for all tensors
- `std <= 1000` for all tensors
- Per-tensor ratio vs king: `<= 50x`

**RMSNorm specific:**
- `NORM_SANITY_MAX_ABS = 10.0`
- `NORM_SANITY_MAX_MEAN_ABS = 2.0`
- `NORM_SANITY_MAX_STD = 1.0`

**Projection tensors (anti-reparameterization):**
- `proj.mean_abs >= 1e-4` (floor)
- `max(norm.mean_abs) / min(proj.mean_abs) <= 1e5` (layer ratio)

#### 3. GPU checks (before evaluation)
- L2 norm per-parameter `<= 5x` king's norm
- Projection `mean_abs >= 2e-5`
- No non-finite values

### Training Hyperparameters (Validated from train_advanced.py)
```python
# Successfully beat king with these settings:
steps = 1000              # More steps = better improvement
batch_size = 8            # Fits in memory
gradient accumulation = 8 # Effective batch = 64
learning_rate = 5e-5      # Conservative, stable
warmup_steps = 100        # Smooth start
weight_decay = 0.01       # Regularization
max_grad_norm = 1.0       # Gradient clipping
optimizer = AdamW         # Standard choice
dtype = bfloat16          # Memory efficient
```

---

## Step-by-Step Execution Plan

### Step 1: Download Current King ✅
```bash
python3 -c "
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained(
    'unconst/Teutonic-III',
    torch_dtype='auto',
    device_map='auto'
)
model.save_pretrained('/tmp/teutonic/king-new')
"
```

### Step 2: Prepare Training Dataset
**Option A: Use FineWeb (Best quality)**
```python
from datasets import load_dataset
dataset = load_dataset(
    "HuggingFaceFW/fineweb",
    name="sample-10BT",  # 10B token sample
    split="train",
    streaming=True
)
```

**Option B: Mixed Dataset (More diverse)**
```python
from datasets import load_dataset, interleave_datasets
fineweb = load_dataset("HuggingFaceFW/fineweb", "sample-10BT", split="train", streaming=True)
c4 = load_dataset("allenai/c4", "en", split="train", streaming=True)
cosmo = load_dataset("HuggingFaceTB/cosmopedia", split="train", streaming=True)

# Mix with weights
dataset = interleave_datasets(
    [fineweb, c4, cosmo],
    probabilities=[0.6, 0.2, 0.2],
    seed=42
)
```

### Step 3: Train with Robust Configuration
- Use validated hyperparameters from train_advanced.py
- Train for 2000-5000 steps (more = better improvement)
- Monitor loss decrease (need >0.01 nats improvement)
- Save checkpoints frequently

### Step 4: Verify Before Submission (CRITICAL!)
**Local Evaluation:**
```bash
python3 evaluate_challenger.py \
  --king-dir /tmp/teutonic/king-new \
  --challenger-dir /tmp/teutonic/challenger-final \
  --num-sequences 1000
```
**Expected output:** `accepted=true, verdict="challenger", lcb > 0.01`

**Sanity Checks:**
```bash
# Check model can load
python3 -c "
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained('/tmp/teutonic/challenger-final')
print('✅ Model loads successfully')
"

# Check no extreme weights
python3 -c "
import torch
from safetensors.torch import load_file
weights = load_file('/tmp/teutonic/challenger-final/model.safetensors')
for k, v in weights.items():
    assert torch.isfinite(v).all(), f'Non-finite in {k}'
    assert v.abs().max() < 5000, f'Extreme values in {k}'
print('✅ All weights pass sanity checks')
"
```

### Step 5: Submit to HuggingFace (PUBLIC!)
```bash
export HF_TOKEN='your_huggingface_token_here'
python3 submit_mainnet.py \
  --challenger-dir /tmp/teutonic/challenger-final \
  --hf-repo-base Ichiro1007 \
  --no-dry-run
```

**CRITICAL: Verify repo is PUBLIC after upload!**
```bash
# Visit: https://huggingface.co/Ichiro1007/Teutonic-III-<name>
# Check: Repo visibility = Public (not Private!)
```

---

## Anti-Rejection Checklist

Before submitting, verify ALL of these:

- [ ] Repository exists and is PUBLIC on HuggingFace
- [ ] Model files uploaded: model.safetensors, config.json, tokenizer files
- [ ] Config matches king exactly (vocab_size, hidden_size, etc.)
- [ ] Local evaluation shows LCB > 0.01 (ideally > 0.1 for safety margin)
- [ ] No NaN/Inf in any tensor
- [ ] Weight norms reasonable (mean_abs < 1000, max_abs < 5000)
- [ ] Projection tensors not too small (mean_abs > 1e-4)
- [ ] Model loads without errors in transformers
- [ ] Repository name matches pattern: Ichiro1007/Teutonic-III-*

---

## Expected Results

Based on successful submissions in dashboard:
- **Conservative goal**: 0.1-0.5 nats improvement (10-50x threshold)
- **Strong goal**: 1.0-2.0 nats improvement (100-200x threshold)
- **Exceptional**: 3.0+ nats improvement (300x+ threshold)

Our previous submission achieved **3.058 nats** on synthetic data!
With real high-quality data, we should achieve **1-3 nats improvement**.

---

## Next Steps

1. Download fresh king model
2. Create production training script with FineWeb dataset
3. Train for 2000-5000 steps
4. Validate locally
5. Submit with all checks passed
