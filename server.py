from flask import Flask, request, jsonify
import numpy as np

# NEW: Import the ML helper to dynamically size the masks!
from ml_model import get_model_vector_size

# ==========================================
# 1. Helper Math & Constants
# ==========================================
PRIME = 2147483647

def recover_secret(shares, prime=PRIME):
    secret = 0
    for i in range(len(shares)):
        x_i, y_i = shares[i]
        num, den = 1, 1
        for j in range(len(shares)):
            if i == j: continue
            x_j, _ = shares[j]
            num = (num * -x_j) % prime
            den = (den * (x_i - x_j)) % prime
        inv_den = pow(int(den), prime - 2, prime)
        lagrange = (y_i * num * inv_den) % prime
        secret = (prime + secret + lagrange) % prime
    return secret

def generate_mask(seed, size, prime=PRIME):
    np.random.seed(int(seed % (2**32 - 1)))
    return np.random.randint(0, prime, size, dtype=np.int64)

class Quantizer:
    def __init__(self, scale_factor=10**4, prime=PRIME):
        self.scale_factor = scale_factor
        self.prime = prime
        self.half_prime = prime // 2
    def decode(self, int_array):
        int_array = int_array % self.prime
        recovered_ints = np.where(int_array > self.half_prime, int_array - self.prime, int_array)
        return recovered_ints / self.scale_factor

# ==========================================
# 2. Server State & Routes
# ==========================================
app = Flask(__name__)
registry = {}
shares_vault = {} 
received_updates = {}
expected_clients = ["A", "B", "C", "D"]

# NEW: Dynamically grab the size of the PyTorch model
VECTOR_SIZE = get_model_vector_size()
quantizer = Quantizer()

@app.route('/register', methods=['POST'])
def register():
    data = request.json
    registry[data['id']] = data['pub_key']
    print(f"[*] Registered Client {data['id']}")
    return jsonify({"status": "success"})

@app.route('/registry', methods=['GET'])
def get_registry():
    return jsonify(registry)

@app.route('/submit_shares', methods=['POST'])
def submit_shares():
    data = request.json
    sender_id = data['id']
    shares_vault[sender_id] = data['shares']
    print(f"[*] Vault secured Double-Masking shares from Client {sender_id}")
    return jsonify({"status": "success"})

@app.route('/update', methods=['POST'])
def receive_update():
    data = request.json
    received_updates[data['id']] = np.array(data['masked_data'], dtype=np.int64)
    print(f"[*] Received double-masked update from Client {data['id']}")
    return jsonify({"status": "success"})

@app.route('/aggregate', methods=['POST'])
def aggregate():
    surviving_ids = set(received_updates.keys())
    dropouts = set(expected_clients) - surviving_ids
    
    print(f"\n[!] Triggering Aggregation. Dropouts detected: {dropouts}")
    aggregate_sum = sum(received_updates.values()) % PRIME
    
    # --- PHASE 1: Strip the Self-Masks of the SURVIVORS ---
    print("[-] Phase 1: Removing Self-Masks for surviving clients...")
    for survivor_id in surviving_ids:
        collected_seed_shares = []
        for peer in expected_clients:
            if peer != survivor_id:
                share_dict = shares_vault[survivor_id].get(peer)
                if share_dict:
                    collected_seed_shares.append(tuple(share_dict['seed_share']))
                    
        recovered_seed = recover_secret(collected_seed_shares)
        self_mask = generate_mask(recovered_seed, VECTOR_SIZE)
        aggregate_sum = (aggregate_sum - self_mask) % PRIME

    # --- PHASE 2: Strip the Pairwise Masks of the DROPOUTS ---
    if len(dropouts) > 0:
        print("[-] Phase 2: Recovering Pairwise masks for dropped clients...")
        for dropped_id in dropouts:
            collected_dh_shares = []
            for peer in expected_clients:
                if peer != dropped_id:
                    share_dict = shares_vault[dropped_id].get(peer)
                    if share_dict:
                        collected_dh_shares.append(tuple(share_dict['dh_share']))
                        
            recovered_priv_key = recover_secret(collected_dh_shares)
            
            for survivor_id in surviving_ids:
                survivor_pub_key = registry[survivor_id]
                recovered_seed = pow(survivor_pub_key, recovered_priv_key, PRIME)
                mask = generate_mask(recovered_seed, VECTOR_SIZE)
                
                if dropped_id > survivor_id:
                    aggregate_sum = (aggregate_sum + mask) % PRIME
                else:
                    aggregate_sum = (aggregate_sum - mask) % PRIME

    final_float_aggregate = quantizer.decode(aggregate_sum)
    
    # NEW: Formatted print statements for massive AI payloads
    print(f"\n=== SECURE AGGREGATION COMPLETE ===")
    print(f"Recovered PyTorch Gradient Vector Size: {len(final_float_aggregate)}")
    print(f"Sample Gradients (First 5): {final_float_aggregate[:5]}")
    print("===================================")
    
    received_updates.clear()
    return jsonify({"status": "success", "aggregate": final_float_aggregate.tolist()})

if __name__ == '__main__':
    print(f"Starting Secure Aggregation Server (Expecting {VECTOR_SIZE} parameters)...")
    app.run(host='0.0.0.0', port=5000)