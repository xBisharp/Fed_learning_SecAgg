import csv
import matplotlib.pyplot as plt

def load_data(filename="secagg_results.csv"):
    data = []
    with open(filename, 'r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            data.append({
                "clients": int(row["clients"]),
                "vector_size": int(row["vector_size"]),
                "dropouts": int(row["dropouts"]),
                "client_mask": float(row["client_mask_time_sec"]),
                "server_rec": float(row["server_recovery_sec"])
            })
    return data

def plot_vector_size(data):
    # Filter: 10 clients, 0 dropouts
    filtered = [d for d in data if d["clients"] == 10 and d["dropouts"] == 0]
    # Sort by vector size just in case
    filtered.sort(key=lambda x: x["vector_size"])
    
    x = [d["vector_size"] for d in filtered]
    y = [d["client_mask"] for d in filtered]

    plt.figure(figsize=(8, 5))
    plt.plot(x, y, marker='o', linestyle='-', color='b', linewidth=2, markersize=8)
    plt.title("Client Masking Time vs. Vector Size\n(Fixed: 10 Clients)", fontsize=14)
    plt.xlabel("Vector Size (Number of Parameters)", fontsize=12)
    plt.ylabel("Time (seconds)", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig("fig1_vector_size.png", dpi=300)
    print("Saved fig1_vector_size.png")
    plt.close()

def plot_client_scaling(data):
    # Filter: 100,000 vector size, 0 dropouts
    filtered = [d for d in data if d["vector_size"] == 100000 and d["dropouts"] == 0]
    filtered.sort(key=lambda x: x["clients"])
    
    x = [d["clients"] for d in filtered]
    y = [d["client_mask"] for d in filtered]

    plt.figure(figsize=(8, 5))
    plt.plot(x, y, marker='s', linestyle='-', color='g', linewidth=2, markersize=8)
    plt.title("Client Masking Time vs. Number of Clients\n(Fixed: 100k Vector Size)", fontsize=14)
    plt.xlabel("Number of Participating Clients", fontsize=12)
    plt.ylabel("Time (seconds)", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig("fig2_clients.png", dpi=300)
    print("Saved fig2_clients.png")
    plt.close()

def plot_dropout_recovery(data):
    # Filter: 30 clients, 100,000 vector size
    filtered = [d for d in data if d["clients"] == 30 and d["vector_size"] == 100000]
    filtered.sort(key=lambda x: x["dropouts"])
    
    # We only want the ones where dropouts > 0 to show recovery time
    filtered = [d for d in filtered if d["dropouts"] > 0]
    
    x = [str(d["dropouts"]) for d in filtered] # String for categorical bar chart
    y = [d["server_rec"] for d in filtered]

    plt.figure(figsize=(8, 5))
    plt.bar(x, y, color='darkred', alpha=0.8, width=0.5)
    plt.title("Server Recovery Time vs. Number of Dropouts\n(Fixed: 30 Clients, 100k Vector Size)", fontsize=14)
    plt.xlabel("Number of Dropped Clients", fontsize=12)
    plt.ylabel("Recovery Time (seconds)", fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Add the exact numbers on top of the bars for clarity
    for i, v in enumerate(y):
        plt.text(i, v + 0.005, f"{v:.4f}s", ha='center', fontweight='bold')
        
    plt.tight_layout()
    plt.savefig("fig3_dropouts.png", dpi=300)
    print("Saved fig3_dropouts.png")
    plt.close()

if __name__ == "__main__":
    print("Generating Academic Figures...")
    dataset = load_data()
    plot_vector_size(dataset)
    plot_client_scaling(dataset)
    plot_dropout_recovery(dataset)
    print("✅ All figures generated successfully! Ready for Chapter 5.")