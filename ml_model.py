# ml_model.py
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

class TinyCNN(nn.Module):
    def __init__(self):
        super(TinyCNN, self).__init__()
        # Input: 1 channel (Grayscale), Output: 4 channels, 3x3 kernel
        self.conv1 = nn.Conv2d(1, 4, kernel_size=3) 
        self.relu = nn.ReLU()
        # Flattened size: 4 channels * 26 * 26 = 2704
        self.fc1 = nn.Linear(4 * 26 * 26, 10) # 10 output classes (Digits 0-9)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = x.view(x.size(0), -1) # Flatten
        x = self.fc1(x)
        return x

def get_model_vector_size():
    """Calculates the exact number of parameters in the model."""
    model = TinyCNN()
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_one_batch_and_get_gradients(client_id):
    model = TinyCNN()
    criterion = nn.CrossEntropyLoss()
    
    seed_val = sum(ord(c) for c in client_id)
    torch.manual_seed(seed_val)
    
    # Simulate a batch of 16 MNIST images (1 color channel, 28x28 pixels)
    inputs = torch.randn(16, 1, 28, 28)
    # Simulate 16 random target labels (Digits 0-9)
    targets = torch.randint(0, 10, (16,))
    
    # PyTorch Training Step
    model.zero_grad()
    outputs = model(inputs)
    loss = criterion(outputs, targets)
    loss.backward() # Computes the gradients!
    
    # Extract and flatten the gradients
    flattened_grads = []
    for param in model.parameters():
        if param.grad is not None:
            flattened_grads.append(param.grad.view(-1))
            
    # Combine into a single 1D numpy array
    final_1d_array = torch.cat(flattened_grads).numpy()
    
    print(f"[PyTorch] Client {client_id} computed Loss: {loss.item():.4f}")
    return final_1d_array