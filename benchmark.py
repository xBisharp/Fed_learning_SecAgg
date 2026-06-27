import time
import numpy as np
import random
import csv
import os

PRIME = 2147483647
DH_G = 16807

class Quantizer:
    def __init__(self, scale_factor=10**4, prime=PRIME):
        self.scale_factor = scale_factor
        self.prime = prime
        self.half_prime = prime // 2
    def encode(self, float_array):
        return np.round(float_array * self.scale_factor).astype(np.int64) % self.prime
    def decode(self, int_array):
        int_array = int_array % self.prime
        recovered = np.where(int_array > self.half_prime, int_array - self.prime, int_array)
        return recovered / self.scale_factor

def _eval_at(poly, x, prime):
    accum = 0
    for coeff in reversed(poly): accum = (accum * x + coeff) % prime
    return accum

def make_shares(secret, threshold, num_shares, prime=PRIME):
    poly = [secret] + [random.randint(1, prime - 1) for _ in range(threshold - 1)]
    return [(x, _eval_at(poly, x, prime)) for x in range(1, num_shares + 1)]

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

def run_benchmark(num_clients, vector_size, dropout_count):
    quantizer = Quantizer()
    threshold = int(num_clients * 0.6) # 60% threshold
    surviving_clients = num_clients - dropout_count
    
    # --- SETUP KEYS ---
    priv_keys = {i: random.randint(1, PRIME-1) for i in range(num_clients)}
    self_seeds = {i: random.randint(1, PRIME-1) for i in range(num_clients)} #Self-seeds
    pub_keys = {i: pow(DH_G, priv_keys[i], PRIME) for i in range(num_clients)}
    
    shared_seeds = {}
    for i in range(num_clients):
        shared_seeds[i] = {}
        for j in range(num_clients):
            if i != j:
                shared_seeds[i][j] = pow(pub_keys[j], priv_keys[i], PRIME)
                
    # --- METRIC 1: Client Masking Time ---
    start_time = time.time()
    dummy_data = np.random.rand(vector_size)
    masked_grad = quantizer.encode(dummy_data)
    
    # Phase A: Pairwise
    for j in range(num_clients):
        if 0 != j:
            mask = generate_mask(shared_seeds[0][j], vector_size)
            if 0 > j: masked_grad = (masked_grad + mask) % PRIME
            else:     masked_grad = (masked_grad - mask) % PRIME
            
    # Phase B: Self-Mask 
    self_mask = generate_mask(self_seeds[0], vector_size)
    masked_grad = (masked_grad + self_mask) % PRIME
    client_mask_time = time.time() - start_time

    # --- SETUP SERVER AGGREGATION ---
    received_updates = [np.random.randint(0, PRIME, vector_size, dtype=np.int64) 
                        for _ in range(surviving_clients)]
    

    aggregate_sum = sum(received_updates) % PRIME
    
    # --- METRIC 2: Server Cryptographic Recovery Phase ---
    start_time = time.time()

    for survivor_id in range(dropout_count, num_clients):
        dummy_shares = [(x, random.randint(1, PRIME)) for x in range(threshold)]
        recovered_seed = recover_secret(dummy_shares)
        self_mask = generate_mask(recovered_seed, vector_size)
        aggregate_sum = (aggregate_sum - self_mask) % PRIME
        
    #  Dropouts (Strip Pairwise Masks)
    for dropped_id in range(dropout_count):
        dummy_shares = [(x, random.randint(1, PRIME)) for x in range(threshold)]
        recovered_priv = recover_secret(dummy_shares)
        
        for survivor_id in range(dropout_count, num_clients):
            recovered_seed = pow(pub_keys[survivor_id], priv_keys[dropped_id], PRIME)
            mask = generate_mask(recovered_seed, vector_size)
            aggregate_sum = (aggregate_sum - mask) % PRIME 
                
    server_recovery_time = time.time() - start_time

    return {
        "clients": num_clients,
        "vector_size": vector_size,
        "dropouts": dropout_count,
        "client_mask_time_sec": client_mask_time,
        "server_recovery_sec": server_recovery_time
    }


if __name__ == "__main__":
    print("=== STARTING DOUBLE-MASKING BENCHMARK ===")
    
    csv_filename = "secagg_results.csv"
    
    test_cases = [
        {"clients": 10, "vector_size": 1000, "dropouts": 0},
        {"clients": 10, "vector_size": 10000, "dropouts": 0},
        {"clients": 10, "vector_size": 100000, "dropouts": 0},
        {"clients": 10, "vector_size": 500000, "dropouts": 0},
        
        {"clients": 5,  "vector_size": 100000, "dropouts": 0},
        {"clients": 20, "vector_size": 100000, "dropouts": 0},
        {"clients": 50, "vector_size": 100000, "dropouts": 0},
        
        {"clients": 30, "vector_size": 100000, "dropouts": 1},
        {"clients": 30, "vector_size": 100000, "dropouts": 5},
        {"clients": 30, "vector_size": 100000, "dropouts": 15}, 
    ]
    
    with open(csv_filename, mode='w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=[
            "clients", "vector_size", "dropouts", 
            "client_mask_time_sec", "server_recovery_sec"
        ])
        writer.writeheader()
        
        print(f"{'Clients':<10} | {'Vector Size':<15} | {'Dropouts':<10} | {'Client Mask (s)':<18} | {'Server Crypto (s)':<15}")
        print("-" * 75)
        
        for case in test_cases:
            result = run_benchmark(case["clients"], case["vector_size"], case["dropouts"])
            writer.writerow(result)
            
            print(f"{result['clients']:<10} | {result['vector_size']:<15} | {result['dropouts']:<10} | "
                  f"{result['client_mask_time_sec']:.4f}{' '*14} | {result['server_recovery_sec']:.4f}")

    print(f"\n Benchmarking complete data saved to {csv_filename}")