#!/usr/bin/env python3
"""Submit a reveal commitment to the blockchain."""
import logging
import sys
import bittensor as bt

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("submit_commitment")

# Configuration
WALLET_NAME = "h"
HOTKEY_NAME = "h01"
NETUID = 3
NETWORK = "finney"
PAYLOAD = "fd5de0fe77c07624:Ichiro1007/Teutonic-III-advanced-1776988776:32c34f31d4268671bf546db485da13a86aa2be9df225dd1faf9736a40e74f31b"
BLOCKS_UNTIL_REVEAL = 3

def main():
    log.info("Connecting to Bittensor network: %s", NETWORK)
    wallet = bt.Wallet(name=WALLET_NAME, hotkey=HOTKEY_NAME)
    subtensor = bt.Subtensor(network=NETWORK)
    
    hotkey = wallet.hotkey.ss58_address
    log.info("Wallet hotkey: %s", hotkey)
    
    # Check if registered
    try:
        meta = subtensor.metagraph(NETUID)
        if hotkey not in meta.hotkeys:
            log.error("Hotkey %s is NOT registered on subnet %d", hotkey[:16], NETUID)
            sys.exit(1)
        uid = meta.hotkeys.index(hotkey)
        log.info("Hotkey registered as UID=%d on subnet %d", uid, NETUID)
    except Exception as e:
        log.warning("Could not verify registration: %s", e)
    
    # Submit commitment
    log.info("Submitting reveal commitment...")
    log.info("Payload: %s", PAYLOAD)
    log.info("Blocks until reveal: %d", BLOCKS_UNTIL_REVEAL)
    
    try:
        success, block = subtensor.set_reveal_commitment(
            wallet=wallet,
            netuid=NETUID,
            data=PAYLOAD,
            blocks_until_reveal=BLOCKS_UNTIL_REVEAL,
        )
        
        if success:
            log.info("✓ Reveal committed at block %d", block)
            log.info("✓ Validator will evaluate after reveal (~%d blocks = ~%d seconds)",
                     BLOCKS_UNTIL_REVEAL, BLOCKS_UNTIL_REVEAL * 12)
        else:
            log.error("✗ Reveal commitment failed")
            sys.exit(1)
    except Exception as e:
        log.error("✗ Error submitting commitment: %s", e)
        sys.exit(1)
    
    log.info("Done!")

if __name__ == "__main__":
    main()
