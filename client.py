import requests
import numpy as np
import random
import sys
import os
import time

# NEW: Import the Machine Learning engine!
from ml_model import train_one_batch_and_get_gradients, get_model_vector_size

# ==========================================
# 1. Helper Math & Constants
# ==========================================
PRIME = 2147483647
DH_G = 16807

# NEW: We dynamically calculate the vector size based on the PyTorch model (27,090 parameters)
VECTOR_SIZE = get_model_vector_size()

class Quantizer:
    def __init__(self, scale_factor=10**4, prime=PRIME):
        self.scale_factor = scale_factor
        self.prime = prime
    def encode(self, float_array):
        scaled = np.round(float_array * self.scale_factor).astype(np.int64)
        return scaled % self.prime

def _eval_at(poly, x, prime):
    accum = 0
    for coeff in reversed(poly):
        accum = (accum * x + coeff) % prime
    return accum

def make_shares(secret, threshold, num_shares, prime=PRIME):
    poly = [secret] + [random.randint(1, prime - 1) for _ in range(threshold - 1)]
    return [(x, _eval_at(poly, x, prime)) for x in range(1, num_shares + 1)]

def generate_mask(seed, size, prime=PRIME):
    np.random.seed(int(seed % (2**32 - 1)))
    return np.random.randint(0, prime, size, dtype=np.int64)

# ==========================================
# 2. Client Logic
# ==========================================
SERVER_URL = os.environ.get("SERVER_URL", "http://127.0.0.1:5000")
EXPECTED_CLIENTS = int(os.environ.get("EXPECTED_CLIENTS", 4))

def run_client(client_id, raw_data):
    print(f"--- Starting Client {client_id} (PyTorch + Double-Masking Enabled) ---")
    quantizer = Quantizer()
    
    # 1. Keys 
    priv_key = random.randint(1, PRIME - 1)
    self_seed = random.randint(1, PRIME - 1) 
    pub_key = pow(DH_G, priv_key, PRIME)
    
    # 2. Register
    requests.post(f"{SERVER_URL}/register", json={"id": client_id, "pub_key": pub_key})
    
    # 3. Automated Polling
    print("Waiting for all clients to register...")
    while True:
        try:
            registry = requests.get(f"{SERVER_URL}/registry").json()
            if len(registry) == EXPECTED_CLIENTS:
                break
        except:
            pass
        time.sleep(1)
        
    peers = [p for p in registry.keys() if p != client_id]
    
    # 4. Generate & Send Shamir Shares
    print("Generating dual Shamir shares...")

# Requires a majority of peers to reconstruct the secret
    dynamic_threshold = len(peers) 
    raw_dh_shares = make_shares(priv_key, threshold=dynamic_threshold, num_shares=len(peers))
    raw_seed_shares = make_shares(self_seed, threshold=dynamic_threshold, num_shares=len(peers))
    


    shares_to_send = {}
    for i, peer in enumerate(peers):
        shares_to_send[peer] = {
            "dh_share": raw_dh_shares[i],
            "seed_share": raw_seed_shares[i]
        }
        
    requests.post(f"{SERVER_URL}/submit_shares", json={"id": client_id, "shares": shares_to_send})
    time.sleep(2) # Buffer for server vault

    # 5. Masking
    print("Applying cryptographic masks...")
    masked_grad = quantizer.encode(raw_data)
    
    # Phase A: Pairwise Masks
    for peer_id in peers:
        seed = pow(registry[peer_id], priv_key, PRIME)
        mask = generate_mask(seed, VECTOR_SIZE)
        if client_id > peer_id:
            masked_grad = (masked_grad + mask) % PRIME
        else:
            masked_grad = (masked_grad - mask) % PRIME
            
    # Phase B: The Self-Mask
    self_mask_array = generate_mask(self_seed, VECTOR_SIZE)
    masked_grad = (masked_grad + self_mask_array) % PRIME
            
    # 6. Send
    print("Sending double-masked update to server...")
    requests.post(f"{SERVER_URL}/update", json={"id": client_id, "masked_data": masked_grad.tolist()})
    print(f"Client {client_id} finished Round 2 successfully!")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(1)
    cid = sys.argv[1]
    
    # NEW: Spin up the PyTorch engine and compute real neural network gradients!
    print(f"Initializing PyTorch Engine for Client {cid}...")
    real_ml_data = train_one_batch_and_get_gradients(cid)
        
    run_client(cid, real_ml_data)