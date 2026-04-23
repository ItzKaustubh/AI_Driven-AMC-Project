import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from signal_generator import generate_signals
from model_architecture import ModulationCNN

def evaluate_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load the trained model
    model = ModulationCNN().to(device)
    model.load_state_dict(torch.load("amc_model.pth"))
    model.eval()

    # Generate unseen testing data
    X_test, y_test = generate_signals(num_samples=1000, snr_db=20)
    X_tensor = torch.FloatTensor(X_test).to(device)
    
    # Make Predictions
    with torch.no_grad():
        outputs = model(X_tensor)
        _, predicted = torch.max(outputs.data, 1)
        
    y_pred = predicted.cpu().numpy()
    
    # Calculate Accuracy
    accuracy = (y_pred == y_test).sum() / len(y_test) * 100
    print(f"Model Testing Accuracy at 5dB SNR: {accuracy:.2f}%")

    # Generate Confusion Matrix Graph
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['ASK', 'FSK', 'PSK'])
    
    fig, ax = plt.subplots(figsize=(6,6))
    disp.plot(ax=ax, cmap=plt.cm.Blues)
    plt.title("Confusion Matrix: Modulation Classification")
    plt.savefig("confusion_matrix.png")
    print("Saved confusion_matrix.png for your report.")
    plt.show()

if __name__ == "__main__":
    evaluate_model()