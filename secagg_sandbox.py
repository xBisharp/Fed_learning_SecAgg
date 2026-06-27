import numpy as np
import random

PRIME = 2147483647  # A Mersenne Prime (2**31 - 1) for our Finite Field
DH_G = 16807        # Standard generator for Diffie-Hellman
VECTOR_SIZE = 4    

class Quantizer:
    def __init__(self, scale_factor=10**4, prime=PRIME):
        self.scale_factor = scale_factor
        self.prime = prime
        self.half_prime = prime // 2

    def encode(self, float_array):
        """Converts ML floats to finite field integers."""
        scaled = np.round(float_array * self.scale_factor).astype(np.int64)
        return scaled % self.prime

    def decode(self, int_array):
        """Converts finite field integers back to ML floats."""
        int_array = int_array % self.prime
        # Recover negative numbers (if value > P/2, it was negative)
        recovered_ints = np.where(int_array > self.half_prime, 
                                  int_array - self.prime, 
                                  int_array)
        return recovered_ints / self.scale_factor

def _eval_at(poly, x, prime):
    accum = 0
    for coeff in reversed(poly):
        accum = (accum * x + coeff) % prime
    return accum

def make_shares(secret, threshold, num_shares, prime=PRIME):
    """Splits a secret into shares using a random polynomial."""
    poly = [secret] + [random.randint(1, prime - 1) for _ in range(threshold - 1)]
    return [(x, _eval_at(poly, x, prime)) for x in range(1, num_shares + 1)]

def recover_secret(shares, prime=PRIME):
    """Reconstructs the secret using Lagrange Interpolation."""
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
    """PRG: Expands a seed into a large integer mask array."""
    np.random.seed(int(seed % (2**32 - 1)))
    return np.random.randint(0, prime, size, dtype=np.int64)

class SecAggClient:
    def __init__(self, client_id, raw_float_data):
        self.id = client_id
        self.raw_data = raw_float_data
        
        # DH Keys
        self.priv_key = random.randint(1, PRIME - 1)
        self.pub_key = pow(DH_G, self.priv_key, PRIME)
        
        # State
        self.peer_pub_keys = {}
        self.shared_seeds = {}
        self.shares_i_hold = {}  

    def receive_registry(self, registry):
        self.peer_pub_keys = registry
        for peer_id, peer_pub in self.peer_pub_keys.items():
            if peer_id != self.id:
                self.shared_seeds[peer_id] = pow(peer_pub, self.priv_key, PRIME)

    def generate_my_shares(self, threshold, peers):
        shares = make_shares(self.priv_key, threshold, len(peers))
        return {peer: shares[i] for i, peer in enumerate(peers)}

    def store_peer_share(self, peer_id, share):
        self.shares_i_hold[peer_id] = share

    def compute_masked_update(self, quantizer):
        # 1. Quantize floats to field integers
        encoded_data = quantizer.encode(self.raw_data)
        masked_grad = np.copy(encoded_data)
        
        # 2. Apply Masks
        for peer_id, seed in self.shared_seeds.items():
            mask = generate_mask(seed, VECTOR_SIZE)
            # Strict ordering to ensure cancellation
            if self.id > peer_id:
                masked_grad = (masked_grad + mask) % PRIME
            else:
                masked_grad = (masked_grad - mask) % PRIME
                
        return masked_grad

class SecAggServer:
    def __init__(self):
        self.registry = {}
        self.received_updates = {}

    def register_client(self, client_id, pub_key):
        self.registry[client_id] = pub_key

    def collect_update(self, client_id, masked_data):
        self.received_updates[client_id] = masked_data

    def aggregate_and_recover(self, expected_ids, shares_from_survivors, quantizer):
        surviving_ids = set(self.received_updates.keys())
        dropouts = set(expected_ids) - surviving_ids
        
        print(f"\n[Server] Detected dropouts: {dropouts}")
        
        # 1. Sum what we have, modulo PRIME
        aggregate = sum(self.received_updates.values()) % PRIME
        
        # 2. Fix the sum for each dropout
        for dropped_id in dropouts:
            print(f"[Server] Reconstructing Private Key for {dropped_id} using shares...")
            collected_shares = [shares_from_survivors[sid][dropped_id] for sid in surviving_ids]
            recovered_priv_key = recover_secret(collected_shares)
            
            # 3. Regenerate and remove missing masks
            for survivor_id in surviving_ids:
                survivor_pub_key = self.registry[survivor_id]
                recovered_seed = pow(survivor_pub_key, recovered_priv_key, PRIME)
                mask = generate_mask(recovered_seed, VECTOR_SIZE)
                
                if dropped_id > survivor_id:
                    aggregate = (aggregate + mask) % PRIME # Cancel subtraction
                else:
                    aggregate = (aggregate - mask) % PRIME # Cancel addition
                    
        # 4. Decode the final integer sum back to floats
        return quantizer.decode(aggregate)


if __name__ == "__main__":
    print("=== INITIALIZING SECURE AGGREGATION SANDBOX ===")
    quantizer = Quantizer(scale_factor=10000)
    server = SecAggServer()
    
    # Realistic neural network gradients (floats with negatives)
    client_A = SecAggClient("A", np.array([0.153, -0.992, 1.005, -0.001]))
    client_B = SecAggClient("B", np.array([-0.100, 0.500, -2.000, 0.005]))
    client_C = SecAggClient("C", np.array([0.050, -0.100, 0.500, -0.500]))
    
    clients = {"A": client_A, "B": client_B, "C": client_C}
    client_ids = list(clients.keys())

    print("\n--- ROUND 0: Key Exchange ---")
    for cid, client in clients.items():
        server.register_client(cid, client.pub_key)
    for client in clients.values():
        client.receive_registry(server.registry)
    print("Public Keys exchanged and pairwise seeds computed.")

    print("\n--- ROUND 1: Share Distribution ---")
    # Threshold = 2 (Any 2 clients can recover a missing key)
    for sender_id, sender_client in clients.items():
        peers = [pid for pid in client_ids if pid != sender_id]
        shares_to_send = sender_client.generate_my_shares(threshold=2, peers=peers)
        for receiver_id, share in shares_to_send.items():
            clients[receiver_id].store_peer_share(sender_id, share)
    print("Shamir's Secret Shares distributed securely.")

    print("\n--- ROUND 2: Masked Input Collection ---")
    server.collect_update("A", client_A.compute_masked_update(quantizer))
    print("Client A sent masked update.")
    server.collect_update("B", client_B.compute_masked_update(quantizer))
    print("Client B sent masked update.")
    
    # CLIENT C DROPS OUT!
    print("Client C DROPPED OUT (Connection Lost)! Did not send update.")

    print("\n--- ROUND 3: Aggregation and Recovery ---")
    # Server collects stored shares from the survivors
    shares_from_survivors = {
        "A": client_A.shares_i_hold,
        "B": client_B.shares_i_hold
    }
    
    final_aggregate = server.aggregate_and_recover(client_ids, shares_from_survivors, quantizer)
    
    print("\n=== FINAL RESULTS ===")
    print(f"Final Repaired Server Aggregate: {final_aggregate}")
    
    # Truth check: Because C dropped out, the true answer is A + B
    true_aggregate = client_A.raw_data + client_B.raw_data
    print(f"True Expected Aggregate (A+B):   {true_aggregate}")
    
    if np.allclose(final_aggregate, true_aggregate, atol=1e-4):
        print("\nTHESIS MILESTONE ACHIEVED: End-to-end math is perfect!")
    else:
        print("\nFAILURE: Math mismatch.")