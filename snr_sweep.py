import torch
import matplotlib.pyplot as plt
from signal_generator import generate_signals
from model_architecture import ModulationCNN

def plot_snr_curve():
    # 1. Setup Device and Load Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ModulationCNN().to(device)
    model.load_state_dict(torch.load("amc_model.pth"))
    model.eval() # Set to evaluation mode

    # 2. Define the Noise Levels to Test
    snr_levels = [0, 5, 10, 15, 20, 25]
    accuracies = []

    print("Running RF Channel Simulation Sweep...")
    
    # 3. Test the AI at every single noise level
    for snr in snr_levels:
        X_test, y_test = generate_signals(num_samples=1000, snr_db=snr)
        X_tensor = torch.FloatTensor(X_test).to(device)
        
        with torch.no_grad():
            outputs = model(X_tensor)
            _, predicted = torch.max(outputs.data, 1)
            
        y_pred = predicted.cpu().numpy()
        accuracy = (y_pred == y_test).sum() / len(y_test) * 100
        accuracies.append(accuracy)
        print(f"SNR: {snr}dB -> Accuracy: {accuracy:.2f}%")

    # 4. Generate the Academic Graph for your PDF
    plt.figure(figsize=(8, 5))
    plt.plot(snr_levels, accuracies, marker='o', linestyle='-', color='b', linewidth=2)
    
    # Formatting to make it look like a research paper
    plt.title("AI Model Robustness: Accuracy vs. Channel SNR")
    plt.xlabel("Signal-to-Noise Ratio (dB)")
    plt.ylabel("Classification Accuracy (%)")
    plt.axhline(y=33.3, color='r', linestyle='--', label="Random Guessing Baseline (33.3%)")
    plt.legend()
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.ylim(20, 105)
    
    plt.savefig("accuracy_vs_snr_curve.png", dpi=300, bbox_inches='tight')
    print("\nSuccess! Saved accuracy_vs_snr_curve.png for your project report.")
    plt.show()

if __name__ == "__main__":
    plot_snr_curve()