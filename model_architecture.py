import torch
import torch.nn as nn

class ModulationCNN(nn.Module):
    def __init__(self):
        super(ModulationCNN, self).__init__()
        
        # Layer 1: Feature Extraction
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=7, padding=3)
        self.bn1 = nn.BatchNorm1d(32) # Stabilizes training
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2)
        
        # Layer 2: Deep Pattern Recognition
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(64)
        
        # Layer 3: Advanced Filtering
        self.conv3 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128)
        
        # Fully connected classification layers
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(0.5) # Prevents overfitting by dropping 50% of connections
        
        # Math: 128 channels * (128 starting length / 2 / 2 / 2 for three pool layers) = 16
        self.fc1 = nn.Linear(128 * 16, 128) 
        self.fc2 = nn.Linear(128, 3) # 3 Output classes: ASK, FSK, PSK

    def forward(self, x):
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        x = self.pool(self.relu(self.bn3(self.conv3(x))))
        x = self.flatten(x)
        x = self.dropout(x)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x