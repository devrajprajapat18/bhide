import numpy as np
import matplotlib.pyplot as plt

def linear_convolution_direct(x, h):
    """
    Direct computation of linear convolution
    y[n] = sum(x[k] * h[n-k]) for all k
    """
    N = len(x)
    M = len(h)
    y_length = N + M - 1
    y = np.zeros(y_length)
    
    for n in range(y_length):
        for k in range(N):
            if 0 <= n - k < M:
                y[n] += x[k] * h[n - k]
    
    return y

def linear_convolution_dft(x, h):
    """
    Linear convolution using DFT method
    Steps:
    1. Zero-pad both sequences to length N+M-1
    2. Compute DFT of both sequences
    3. Multiply the DFTs (element-wise)
    4. Compute IDFT to get the result
    """
    N = len(x)
    M = len(h)
    L = N + M - 1  # Length of linear convolution
    
    # Zero-pad both sequences
    x_padded = np.pad(x, (0, L - N), mode='constant')
    h_padded = np.pad(h, (0, L - M), mode='constant')
    
    # Compute DFT
    X = np.fft.fft(x_padded)
    H = np.fft.fft(h_padded)
    
    # Multiply in frequency domain
    Y = X * H
    
    # Compute IDFT to get result
    y = np.fft.ifft(Y)
    
    return y.real

def main():
    print("=" * 70)
    print("LINEAR CONVOLUTION USING DFT")
    print("=" * 70)
    
    # Example 1: Simple sequences
    print("\nExample 1: Simple Sequences")
    print("-" * 70)
    
    x1 = np.array([1, 2, 3])
    h1 = np.array([1, 1, 1])
    
    print(f"Sequence x: {x1}")
    print(f"Sequence h: {h1}")
    
    # Direct method
    y1_direct = linear_convolution_direct(x1, h1)
    print(f"\nLinear Convolution (Direct method): {y1_direct}")
    
    # DFT method
    y1_dft = linear_convolution_dft(x1, h1)
    print(f"Linear Convolution (DFT method):    {y1_dft}")
    
    # NumPy's built-in convolution for verification
    y1_numpy = np.convolve(x1, h1)
    print(f"Linear Convolution (NumPy convolve): {y1_numpy}")
    
    # Verify all methods give same result
    print(f"\nVerification:")
    print(f"  DFT matches Direct? {np.allclose(y1_direct, y1_dft)}")
    print(f"  DFT matches NumPy?  {np.allclose(y1_numpy, y1_dft)}")
    
    # Example 2: Longer sequences
    print("\n" + "=" * 70)
    print("Example 2: Longer Sequences")
    print("-" * 70)
    
    x2 = np.array([1, 2, 3, 4, 5])
    h2 = np.array([1, 0, -1])
    
    print(f"Sequence x: {x2}")
    print(f"Sequence h: {h2}")
    
    y2_direct = linear_convolution_direct(x2, h2)
    y2_dft = linear_convolution_dft(x2, h2)
    
    print(f"\nLinear Convolution (Direct): {y2_direct}")
    print(f"Linear Convolution (DFT):    {y2_dft}")
    print(f"Match? {np.allclose(y2_direct, y2_dft)}")
    
    # Example 3: Signal filtering application
    print("\n" + "=" * 70)
    print("Example 3: Signal Filtering Application")
    print("-" * 70)
    
    # Create a noisy signal
    N = 100
    n = np.arange(N)
    clean_signal = np.sin(2 * np.pi * 3 * n / N)
    noise = 0.3 * np.random.randn(N)
    noisy_signal = clean_signal + noise
    
    # Create a simple averaging filter (low-pass)
    filter_length = 5
    h3 = np.ones(filter_length) / filter_length
    
    print(f"Signal length: {N}")
    print(f"Filter (moving average): length = {filter_length}")
    
    # Apply filter using convolution
    filtered_signal = linear_convolution_dft(noisy_signal, h3)
    
    print(f"Output length: {len(filtered_signal)}")
    
    # Visualization
    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    fig.suptitle('Linear Convolution using DFT', fontsize=14, fontweight='bold')
    
    # Example 1 visualization
    n1 = np.arange(len(x1))
    axes[0, 0].stem(n1, x1, basefmt=' ', label='x[n]', linefmt='C0-', markerfmt='C0o')
    axes[0, 0].set_title('Example 1: Input x[n]')
    axes[0, 0].set_xlabel('n')
    axes[0, 0].set_ylabel('Amplitude')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    n1_h = np.arange(len(h1))
    axes[0, 1].stem(n1_h, h1, basefmt=' ', label='h[n]', linefmt='C1-', markerfmt='C1o')
    axes[0, 1].set_title('Example 1: Impulse Response h[n]')
    axes[0, 1].set_xlabel('n')
    axes[0, 1].set_ylabel('Amplitude')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()
    
    n1_y = np.arange(len(y1_dft))
    axes[1, 0].stem(n1_y, y1_dft, basefmt=' ', label='y[n] = x[n] * h[n]', linefmt='C2-', markerfmt='C2o')
    axes[1, 0].set_title('Example 1: Output y[n] (Convolution Result)')
    axes[1, 0].set_xlabel('n')
    axes[1, 0].set_ylabel('Amplitude')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()
    
    # Example 2 visualization
    n2 = np.arange(len(x2))
    axes[1, 1].stem(n2, x2, basefmt=' ', label='x[n]', linefmt='C0-', markerfmt='C0o')
    n2_h = np.arange(len(h2))
    axes[1, 1].stem(n2_h, h2, basefmt=' ', label='h[n]', linefmt='C1-', markerfmt='C1o')
    axes[1, 1].set_title('Example 2: Inputs')
    axes[1, 1].set_xlabel('n')
    axes[1, 1].set_ylabel('Amplitude')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()
    
    # Example 3 - Signal filtering
    axes[2, 0].plot(n, noisy_signal, alpha=0.5, label='Noisy Signal', linewidth=1)
    axes[2, 0].plot(n, clean_signal, 'r--', label='Clean Signal', linewidth=2)
    axes[2, 0].set_title('Example 3: Original Signals')
    axes[2, 0].set_xlabel('Sample (n)')
    axes[2, 0].set_ylabel('Amplitude')
    axes[2, 0].grid(True, alpha=0.3)
    axes[2, 0].legend()
    axes[2, 0].set_xlim([0, 100])
    
    # Trim filtered signal to match original length for comparison
    filtered_trimmed = filtered_signal[filter_length//2 : filter_length//2 + N]
    axes[2, 1].plot(n, noisy_signal, alpha=0.3, label='Noisy Signal', linewidth=1)
    axes[2, 1].plot(n, filtered_trimmed, 'g-', label='Filtered Signal', linewidth=2)
    axes[2, 1].plot(n, clean_signal, 'r--', label='Clean Signal', linewidth=1.5)
    axes[2, 1].set_title('Example 3: Filtered Result')
    axes[2, 1].set_xlabel('Sample (n)')
    axes[2, 1].set_ylabel('Amplitude')
    axes[2, 1].grid(True, alpha=0.3)
    axes[2, 1].legend()
    axes[2, 1].set_xlim([0, 100])
    
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/linear_convolution_dft.png', dpi=300, bbox_inches='tight')
    print("\n✓ Plot saved to 'linear_convolution_dft.png'")
    
    # Demonstrate the DFT property
    print("\n" + "=" * 70)
    print("DFT Property: Convolution Theorem")
    print("-" * 70)
    
    x_test = np.array([1, 2, 3])
    h_test = np.array([1, 1])
    
    # Zero-pad
    L = len(x_test) + len(h_test) - 1
    x_padded = np.pad(x_test, (0, L - len(x_test)), mode='constant')
    h_padded = np.pad(h_test, (0, L - len(h_test)), mode='constant')
    
    # Method 1: Time domain convolution
    y_time = np.convolve(x_test, h_test)
    
    # Method 2: Frequency domain multiplication
    X = np.fft.fft(x_padded)
    H = np.fft.fft(h_padded)
    Y = X * H
    y_freq = np.fft.ifft(Y).real
    
    print(f"\nSequence x: {x_test}")
    print(f"Sequence h: {h_test}")
    print(f"\nConvolution Theorem states: x[n] * h[n] ↔ X[k] · H[k]")
    print(f"\nTime domain convolution:      {y_time}")
    print(f"Frequency domain (IDFT(X·H)): {y_freq}")
    print(f"Results match? {np.allclose(y_time, y_freq)}")
    
    print("\n" + "=" * 70)
    print("Key Points:")
    print("-" * 70)
    print("1. Linear convolution output length = len(x) + len(h) - 1")
    print("2. Zero-padding prevents circular convolution")
    print("3. DFT method: y[n] = IDFT(DFT(x) · DFT(h))")
    print("4. More efficient for long sequences (FFT: O(N log N))")
    print("5. Useful for filtering, system analysis, and signal processing")
    print("=" * 70)

if __name__ == "__main__":
    main()
