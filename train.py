import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from signal_generator import generate_signals
from model_architecture import ModulationCNN

def train_model():
    # 1. Device Configuration (CRITICAL for your hardware)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    # 2. Generate Training Data (Simulating a noisy environment, SNR = 5dB)
    print("Generating synthetic wireless signals...")
    X_train, y_train = generate_signals(num_samples=20000, snr_db=5)
    
    # Convert numpy arrays to PyTorch tensors
    X_tensor = torch.FloatTensor(X_train).to(device)
    y_tensor = torch.LongTensor(y_train).to(device)
    
    dataset = TensorDataset(X_tensor, y_tensor)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

    # 3. Initialize Model, Loss Function, and Optimizer
    model = ModulationCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 4. Training Loop
    epochs = 50
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for batch_X, batch_y in dataloader:
            optimizer.zero_grad()      # Clear old gradients
            outputs = model(batch_X)   # Forward pass
            loss = criterion(outputs, batch_y) # Calculate error
            loss.backward()            # Backpropagation
            optimizer.step()           # Update weights
            
            running_loss += loss.item()
            
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(dataloader):.4f}")

    # 5. Save the trained weights for the evaluation script
    torch.save(model.state_dict(), "amc_model.pth")
    print("Training Complete. Model saved to amc_model.pth")

if __name__ == "__main__":
    train_model()