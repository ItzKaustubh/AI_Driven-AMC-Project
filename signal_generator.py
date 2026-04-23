import numpy as np

def generate_signals(num_samples=1000, sequence_length=128, snr_db=10):
    """
    Generates synthetic ASK, FSK, and PSK signals with Additive White Gaussian Noise (AWGN).
    """
    t = np.linspace(0, 1, sequence_length)
    fc = 10 # Carrier frequency
    
    X = []
    y = [] # 0: ASK, 1: FSK, 2: PSK
    
    for _ in range(num_samples):
        # Generate random binary data (0s and 1s)
        binary_data = np.random.randint(0, 2)
        
        # 1. Amplitude Shift Keying (ASK) - Uses Amplitudes 0.5 and 1.5
        ask_amp = 1.5 if binary_data == 1 else 0.5
        ask_signal = ask_amp * np.sin(2 * np.pi * fc * t)
        
        # 2. Frequency Shift Keying (FSK) - Uses Frequencies 20Hz and 30Hz
        fsk_freq = fc * 2 if binary_data == 1 else fc * 3
        fsk_signal = np.sin(2 * np.pi * fsk_freq * t)
        
        # 3. Phase Shift Keying (PSK) - Uses Phases 90-deg and 180-deg
        psk_phase = np.pi / 2 if binary_data == 1 else np.pi
        psk_signal = np.sin(2 * np.pi * fc * t + psk_phase)
        
        X.extend([ask_signal, fsk_signal, psk_signal])
        y.extend([0, 1, 2])
        
    X = np.array(X)
    y = np.array(y)
    
    # Add AWGN Noise based on SNR
    signal_power = np.mean(X**2)
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    noise = np.random.normal(0, np.sqrt(noise_power), X.shape)
    
    X_noisy = X + noise
    
    # Reshape for PyTorch CNN (Batch, Channels, Length)
    X_noisy = X_noisy.reshape(-1, 1, sequence_length)
    
    return X_noisy, y

if __name__ == "__main__":
    # Test to ensure it runs
    X, y = generate_signals(num_samples=10)
    print(f"Generated Dataset Shape: {X.shape}, Labels Shape: {y.shape}")