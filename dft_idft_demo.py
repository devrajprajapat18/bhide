
import numpy as np
import matplotlib.pyplot as plt

def compute_dft_manual(x):
    """
    Manually compute DFT using the formula
    X[k] = sum(x[n] * e^(-j*2*pi*k*n/N)) for n = 0 to N-1
    """
    N = len(x)
    X = np.zeros(N, dtype=complex)
    
    for k in range(N):
        for n in range(N):
            X[k] += x[n] * np.exp(-2j * np.pi * k * n / N)
    
    return X

def compute_idft_manual(X):
    """
    Manually compute IDFT using the formula
    x[n] = (1/N) * sum(X[k] * e^(j*2*pi*k*n/N)) for k = 0 to N-1
    """
    N = len(X)
    x = np.zeros(N, dtype=complex)
    
    for n in range(N):
        for k in range(N):
            x[n] += X[k] * np.exp(2j * np.pi * k * n / N)
        x[n] /= N
    
    return x

def main():
    # Example 1: Simple sequence
    print("=" * 60)
    print("Example 1: Simple Sequence [1, 2, 3, 4]")
    print("=" * 60)
    
    x1 = np.array([1, 2, 3, 4])
    print(f"\nOriginal sequence: {x1}")
    
    # Compute DFT using manual method
    X1_manual = compute_dft_manual(x1)
    print(f"\nDFT (Manual calculation):")
    for i, val in enumerate(X1_manual):
        print(f"  X[{i}] = {val:.4f}")
    
    # Compute DFT using NumPy FFT
    X1_numpy = np.fft.fft(x1)
    print(f"\nDFT (NumPy FFT):")
    for i, val in enumerate(X1_numpy):
        print(f"  X[{i}] = {val:.4f}")
    
    # Verify IDFT
    x1_recovered = compute_idft_manual(X1_manual)
    print(f"\nRecovered sequence (IDFT): {np.real(x1_recovered)}")
    print(f"Verification: Original matches recovered? {np.allclose(x1, x1_recovered.real)}")
    
    # Example 2: Sinusoidal signal
    print("\n" + "=" * 60)
    print("Example 2: Sinusoidal Signal")
    print("=" * 60)
    
    # Create a sinusoidal signal
    N = 64
    n = np.arange(N)
    frequency = 5  # frequency component
    x2 = np.sin(2 * np.pi * frequency * n / N)
    
    print(f"\nSignal: sin(2π * {frequency} * n / {N})")
    print(f"Number of samples: {N}")
    
    # Compute DFT
    X2 = np.fft.fft(x2)
    
    # Compute magnitude and phase
    magnitude = np.abs(X2)
    phase = np.angle(X2)
    
    print(f"\nDFT computed with {N} points")
    print(f"Peak magnitude at frequency bins: {np.where(magnitude > 1)[0]}")
    
    # Compute IDFT
    x2_recovered = np.fft.ifft(X2)
    
    print(f"\nIDFT verification:")
    print(f"  Max error: {np.max(np.abs(x2 - x2_recovered.real)):.2e}")
    print(f"  Signals match? {np.allclose(x2, x2_recovered.real)}")
    
    # Visualization
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle('DFT and IDFT Analysis', fontsize=14, fontweight='bold')
    
    # Original signal
    axes[0, 0].stem(n[:32], x2[:32], basefmt=' ')
    axes[0, 0].set_title('Original Signal (first 32 samples)')
    axes[0, 0].set_xlabel('Sample (n)')
    axes[0, 0].set_ylabel('Amplitude')
    axes[0, 0].grid(True, alpha=0.3)
    
    # DFT Magnitude
    axes[0, 1].stem(np.arange(N), magnitude, basefmt=' ')
    axes[0, 1].set_title('DFT Magnitude Spectrum')
    axes[0, 1].set_xlabel('Frequency Bin (k)')
    axes[0, 1].set_ylabel('|X[k]|')
    axes[0, 1].grid(True, alpha=0.3)
    
    # DFT Phase
    axes[1, 0].stem(np.arange(N), phase, basefmt=' ')
    axes[1, 0].set_title('DFT Phase Spectrum')
    axes[1, 0].set_xlabel('Frequency Bin (k)')
    axes[1, 0].set_ylabel('∠X[k] (radians)')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Recovered signal
    axes[1, 1].stem(n[:32], x2_recovered.real[:32], basefmt=' ')
    axes[1, 1].set_title('Recovered Signal via IDFT (first 32 samples)')
    axes[1, 1].set_xlabel('Sample (n)')
    axes[1, 1].set_ylabel('Amplitude')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/dft_idft_analysis.png', dpi=300, bbox_inches='tight')
    print("\n✓ Plot saved to 'dft_idft_analysis.png'")
    
    # Example 3: Properties of DFT
    print("\n" + "=" * 60)
    print("Example 3: DFT Properties")
    print("=" * 60)
    
    x3 = np.array([1, 2, 3, 4, 5])
    X3 = np.fft.fft(x3)
    
    print(f"\nSequence: {x3}")
    print(f"DFT: {X3}")
    print(f"\nParseval's Theorem:")
    print(f"  Energy in time domain: {np.sum(np.abs(x3)**2):.4f}")
    print(f"  Energy in frequency domain: {np.sum(np.abs(X3)**2) / len(x3):.4f}")
    print(f"  (Should be equal)")

if __name__ == "__main__":
    main()
