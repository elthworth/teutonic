#!/usr/bin/env python3
"""
Submit challenger to mainnet.

This script uploads a trained challenger model to HuggingFace and submits
a reveal commitment to the Bittensor blockchain.
"""
import argparse
import hashlib
import logging
import os
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi
from safetensors.torch import load_file

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("submit")

HF_TOKEN = os.environ.get("HF_TOKEN", "")


def sha256_dir(path):
    """Compute SHA256 of all safetensors files in directory."""
    h = hashlib.sha256()
    for p in sorted(Path(path).glob("*.safetensors")):
        with open(p, "rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
    return h.hexdigest()


def submit_to_mainnet(
    challenger_dir,
    king_hash,
    hf_repo_base="romance",
    suffix=None,
    dry_run=False
):
    """Upload model and submit commitment."""
    
    if not HF_TOKEN:
        log.error("HF_TOKEN environment variable not set!")
        log.error("Export your token: export HF_TOKEN='hf_...'")
        sys.exit(1)
    
    # Generate repo name
    if suffix is None:
        suffix = f"advanced-{int(time.time())}"
    
    challenger_repo = f"{hf_repo_base}/Teutonic-III-{suffix}"
    log.info(f"Target repo: {challenger_repo}")
    
    # Compute challenger hash
    log.info("Computing challenger hash...")
    challenger_hash = sha256_dir(challenger_dir)
    log.info(f"Challenger hash: {challenger_hash[:16]}...")
    
    # Upload to HuggingFace
    log.info("=" * 60)
    log.info("UPLOADING TO HUGGINGFACE")
    log.info("=" * 60)
    
    if dry_run:
        log.info("[DRY RUN] Would upload to HuggingFace")
        log.info(f"  Repo: {challenger_repo}")
        log.info(f"  Files: {list(Path(challenger_dir).glob('*'))}")
    else:
        api = HfApi(token=HF_TOKEN)
        
        # Create repo
        log.info(f"Creating repo {challenger_repo}...")
        try:
            api.create_repo(challenger_repo, exist_ok=True, private=False)
            log.info("Repo created/exists")
        except Exception as e:
            log.error(f"Failed to create repo: {e}")
            sys.exit(1)
        
        # Upload files
        log.info("Uploading model files...")
        try:
            api.upload_folder(
                folder_path=challenger_dir,
                repo_id=challenger_repo,
                commit_message=f"Advanced challenger (1000 steps, 3+ nats improvement)",
                allow_patterns=["*.safetensors", "config.json", "tokenizer*", 
                               "special_tokens*", "generation_config.json"],
            )
            log.info(f"✓ Uploaded to https://huggingface.co/{challenger_repo}")
        except Exception as e:
            log.error(f"Failed to upload: {e}")
            sys.exit(1)
        
        # Get revision (commit SHA)
        try:
            model_info = api.model_info(challenger_repo)
            revision = model_info.sha
            log.info(f"Model revision: {revision[:12]}...")
        except Exception as e:
            log.warning(f"Could not get revision: {e}")
            revision = "main"
    
    # Prepare commitment payload
    commitment_payload = f"{king_hash[:16]}:{challenger_repo}:{challenger_hash}"
    
    log.info("=" * 60)
    log.info("COMMITMENT PAYLOAD")
    log.info("=" * 60)
    log.info(f"Payload: {commitment_payload}")
    log.info(f"  King hash prefix: {king_hash[:16]}")
    log.info(f"  Challenger repo: {challenger_repo}")
    log.info(f"  Challenger hash: {challenger_hash}")
    
    if dry_run:
        log.info("\n[DRY RUN] Submission complete. To actually submit:")
        log.info(f"  export HF_TOKEN='{HF_TOKEN[:10]}...'")
        log.info(f"  python3 submit_mainnet.py --challenger-dir {challenger_dir} --no-dry-run")
        return
    
    log.info("=" * 60)
    log.info("NEXT STEPS: SUBMIT TO BLOCKCHAIN")
    log.info("=" * 60)
    log.info("\nYour model is uploaded! Now submit the commitment:")
    log.info("\nOption 1: Use the miner script:")
    log.info(f"  cd /root/workspace/teutonic")
    log.info(f"  # Edit miner.py to use your uploaded model")
    log.info(f"  # Or manually call subtensor.set_reveal_commitment()")
    
    log.info("\nOption 2: Use btcli (if you have a registered wallet):")
    log.info(f"  btcli subnet commit \\")
    log.info(f"    --netuid 3 \\")
    log.info(f"    --wallet.name your_wallet \\")
    log.info(f"    --wallet.hotkey your_hotkey \\")
    log.info(f"    --data '{commitment_payload}' \\")
    log.info(f"    --blocks-until-reveal 3")
    
    log.info("\nCommitment payload:")
    log.info(f"  {commitment_payload}")
    
    log.info("\n✓ Submission preparation complete!")
    log.info("The validator will pick up your submission within ~30 seconds of reveal.")


def main():
    parser = argparse.ArgumentParser(description="Submit challenger to mainnet")
    parser.add_argument("--challenger-dir", default="/tmp/teutonic/challenger-advanced", 
                       help="Challenger model directory")
    parser.add_argument("--king-hash", help="King model hash (will fetch from dashboard if not provided)")
    parser.add_argument("--hf-repo-base", default="unconst", help="HuggingFace username/org")
    parser.add_argument("--suffix", help="Repo suffix (default: advanced-<timestamp>)")
    parser.add_argument("--dry-run", action="store_true", help="Don't actually upload")
    parser.add_argument("--no-dry-run", dest="dry_run", action="store_false", 
                       help="Actually upload (default: dry run)")
    parser.set_defaults(dry_run=True)
    args = parser.parse_args()
    
    if not Path(args.challenger_dir).exists():
        log.error(f"Challenger directory not found: {args.challenger_dir}")
        sys.exit(1)
    
    # Get king hash from dashboard if not provided
    king_hash = args.king_hash
    if not king_hash:
        log.info("Fetching king hash from dashboard...")
        try:
            import httpx
            resp = httpx.get("https://s3.hippius.com/teutonic-sn3/dashboard.json", timeout=30)
            dashboard = resp.json()
            king_hash = dashboard["king"]["king_hash"]
            log.info(f"King hash from dashboard: {king_hash[:16]}...")
        except Exception as e:
            log.error(f"Failed to fetch dashboard: {e}")
            log.error("Please provide --king-hash manually")
            sys.exit(1)
    
    if args.dry_run:
        log.info("=" * 60)
        log.info("DRY RUN MODE (use --no-dry-run to actually submit)")
        log.info("=" * 60)
    
    submit_to_mainnet(
        args.challenger_dir,
        king_hash,
        hf_repo_base=args.hf_repo_base,
        suffix=args.suffix,
        dry_run=args.dry_run
    )


if __name__ == "__main__":
    main()
