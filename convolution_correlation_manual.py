"""
Convolution and Cross-Correlation Implementation
Task 3: Manual implementation without using built-in functions
"""

import numpy as np
import matplotlib.pyplot as plt

class ManualConvolution:
    """Manual implementation of convolution"""
    
    @staticmethod
    def convolve(x, h):
        """
        Manual convolution implementation
        y[n] = Σ x[k] * h[n-k] for all k
        
        Linear convolution output length = len(x) + len(h) - 1
        
        Args:
            x: first signal
            h: second signal
        Returns:
            convolution result
        """
        N = len(x)
        M = len(h)
        L = N + M - 1  # Output length
        
        # Initialize output
        y = np.zeros(L)
        
        # Perform convolution
        for n in range(L):
            for k in range(N):
                # Check if index is valid
                if 0 <= n - k < M:
                    y[n] += x[k] * h[n - k]
        
        return y
    
    @staticmethod
    def convolve_verbose(x, h, show_steps=True):
        """
        Manual convolution with step-by-step output
        """
        N = len(x)
        M = len(h)
        L = N + M - 1
        
        y = np.zeros(L)
        
        if show_steps:
            print(f"\nConvolution: x[n] * h[n]")
            print(f"x[n] = {x}")
            print(f"h[n] = {h}")
            print(f"Output length = {N} + {M} - 1 = {L}\n")
        
        for n in range(L):
            if show_steps:
                print(f"y[{n}] = ", end="")
                terms = []
            
            for k in range(N):
                if 0 <= n - k < M:
                    y[n] += x[k] * h[n - k]
                    if show_steps:
                        terms.append(f"x[{k}]·h[{n-k}] = {x[k]}·{h[n-k]}")
            
            if show_steps:
                print(" + ".join(terms) if terms else "0", end="")
                print(f" = {y[n]:.4f}")
        
        return y


class ManualCrossCorrelation:
    """Manual implementation of cross-correlation"""
    
    @staticmethod
    def cross_correlate(x, y):
        """
        Manual cross-correlation implementation
        R_xy[m] = Σ x[n] * y[n+m] for all n
        
        For finite sequences:
        R_xy[m] = Σ(n=0 to N-1) x[n] * y[n+m]
        
        Args:
            x: first signal
            y: second signal
        Returns:
            cross-correlation result
        """
        N = len(x)
        M = len(y)
        
        # Output length for cross-correlation
        L = N + M - 1
        
        # Initialize output
        R = np.zeros(L)
        
        # Calculate cross-correlation
        # m ranges from -(M-1) to (N-1)
        for m in range(-(M-1), N):
            idx = m + (M - 1)  # Convert to array index
            
            for n in range(N):
                # Check if y[n+m] exists
                if 0 <= n + m < M:
                    R[idx] += x[n] * y[n + m]
        
        return R
    
    @staticmethod
    def auto_correlate(x):
        """
        Auto-correlation: correlation of signal with itself
        R_xx[m] = Σ x[n] * x[n+m]
        
        Args:
            x: signal
        Returns:
            auto-correlation result
        """
        return ManualCrossCorrelation.cross_correlate(x, x)
    
    @staticmethod
    def normalized_cross_correlation(x, y):
        """
        Normalized cross-correlation (correlation coefficient)
        ρ_xy[m] = R_xy[m] / √(R_xx[0] * R_yy[0])
        
        Args:
            x: first signal
            y: second signal
        Returns:
            normalized cross-correlation (-1 to 1)
        """
        R_xy = ManualCrossCorrelation.cross_correlate(x, y)
        R_xx = ManualCrossCorrelation.auto_correlate(x)
        R_yy = ManualCrossCorrelation.auto_correlate(y)
        
        # Normalization factor
        norm_factor = np.sqrt(R_xx[len(x)-1] * R_yy[len(y)-1])
        
        if norm_factor > 0:
            return R_xy / norm_factor
        else:
            return R_xy


def demonstrate_manual_convolution():
    """Demonstrate manual convolution implementation"""
    
    print("=" * 80)
    print("MANUAL CONVOLUTION IMPLEMENTATION (NO BUILT-IN FUNCTIONS)")
    print("=" * 80)
    
    mc = ManualConvolution()
    
    # Example 1: Simple convolution
    print("\n1. SIMPLE CONVOLUTION EXAMPLE")
    print("-" * 80)
    x1 = np.array([1, 2, 3])
    h1 = np.array([1, 1])
    
    y1_manual = mc.convolve_verbose(x1, h1)
    
    # Verify with NumPy
    y1_numpy = np.convolve(x1, h1)
    print(f"\nVerification with NumPy: {y1_numpy}")
    print(f"Results match: {np.allclose(y1_manual, y1_numpy)}")
    
    # Example 2: Longer sequences
    print("\n" + "=" * 80)
    print("2. CONVOLUTION OF LONGER SEQUENCES")
    print("-" * 80)
    x2 = np.array([1, 2, 3, 4, 5])
    h2 = np.array([1, 0, -1])
    
    print(f"x[n] = {x2}")
    print(f"h[n] = {h2}")
    
    y2_manual = mc.convolve(x2, h2)
    y2_numpy = np.convolve(x2, h2)
    
    print(f"\nManual convolution result: {y2_manual}")
    print(f"NumPy convolution result:  {y2_numpy}")
    print(f"Results match: {np.allclose(y2_manual, y2_numpy)}")
    
    # Example 3: Signal smoothing
    print("\n" + "=" * 80)
    print("3. SIGNAL SMOOTHING (MOVING AVERAGE)")
    print("-" * 80)
    
    # Create noisy signal
    np.random.seed(42)
    n = np.arange(20)
    signal = np.sin(2 * np.pi * 0.1 * n) + 0.3 * np.random.randn(20)
    
    # Moving average filter
    filter_length = 3
    ma_filter = np.ones(filter_length) / filter_length
    
    print(f"Signal length: {len(signal)}")
    print(f"Filter: {ma_filter} (moving average)")
    
    smoothed = mc.convolve(signal, ma_filter)
    
    print(f"Smoothed signal length: {len(smoothed)}")
    print(f"First 5 values of original: {signal[:5]}")
    print(f"First 5 values of smoothed: {smoothed[:5]}")
    
    # Example 4: Edge detection
    print("\n" + "=" * 80)
    print("4. EDGE DETECTION (DIFFERENCE OPERATOR)")
    print("-" * 80)
    
    # Step signal
    step_signal = np.concatenate([np.zeros(10), np.ones(10)])
    edge_filter = np.array([1, -1])
    
    print(f"Signal: {step_signal}")
    print(f"Edge detector: {edge_filter}")
    
    edges = mc.convolve(step_signal, edge_filter)
    
    print(f"Detected edges: {edges}")
    print(f"Peak at position: {np.argmax(np.abs(edges))}")
    
    # Visualization
    fig1 = plt.figure(figsize=(16, 12))
    fig1.suptitle('Manual Convolution Implementation', fontsize=14, fontweight='bold')
    
    # Example 1
    ax1 = plt.subplot(3, 4, 1)
    ax1.stem(np.arange(len(x1)), x1, basefmt=' ', linefmt='C0-', markerfmt='C0o')
    ax1.set_title('Example 1: x[n]')
    ax1.set_xlabel('n')
    ax1.set_ylabel('x[n]')
    ax1.grid(True, alpha=0.3)
    
    ax2 = plt.subplot(3, 4, 2)
    ax2.stem(np.arange(len(h1)), h1, basefmt=' ', linefmt='C1-', markerfmt='C1o')
    ax2.set_title('Example 1: h[n]')
    ax2.set_xlabel('n')
    ax2.set_ylabel('h[n]')
    ax2.grid(True, alpha=0.3)
    
    ax3 = plt.subplot(3, 4, 3)
    ax3.stem(np.arange(len(y1_manual)), y1_manual, basefmt=' ', linefmt='C2-', markerfmt='C2o')
    ax3.set_title('Example 1: y[n] = x[n] * h[n]')
    ax3.set_xlabel('n')
    ax3.set_ylabel('y[n]')
    ax3.grid(True, alpha=0.3)
    
    # Example 2
    ax4 = plt.subplot(3, 4, 5)
    ax4.stem(np.arange(len(x2)), x2, basefmt=' ', linefmt='C3-', markerfmt='C3o')
    ax4.set_title('Example 2: x[n]')
    ax4.set_xlabel('n')
    ax4.set_ylabel('x[n]')
    ax4.grid(True, alpha=0.3)
    
    ax5 = plt.subplot(3, 4, 6)
    ax5.stem(np.arange(len(h2)), h2, basefmt=' ', linefmt='C4-', markerfmt='C4o')
    ax5.set_title('Example 2: h[n]')
    ax5.set_xlabel('n')
    ax5.set_ylabel('h[n]')
    ax5.grid(True, alpha=0.3)
    
    ax6 = plt.subplot(3, 4, 7)
    ax6.stem(np.arange(len(y2_manual)), y2_manual, basefmt=' ', linefmt='C5-', markerfmt='C5o')
    ax6.set_title('Example 2: y[n] = x[n] * h[n]')
    ax6.set_xlabel('n')
    ax6.set_ylabel('y[n]')
    ax6.grid(True, alpha=0.3)
    
    # Example 3 - Signal smoothing
    ax7 = plt.subplot(3, 4, 9)
    ax7.plot(n, signal, 'b-o', label='Noisy signal', alpha=0.6, markersize=4)
    ax7.set_title('Example 3: Noisy Signal')
    ax7.set_xlabel('n')
    ax7.set_ylabel('Amplitude')
    ax7.legend()
    ax7.grid(True, alpha=0.3)
    
    ax8 = plt.subplot(3, 4, 10)
    ax8.stem(np.arange(len(ma_filter)), ma_filter, basefmt=' ', linefmt='C6-', markerfmt='C6o')
    ax8.set_title('Moving Average Filter')
    ax8.set_xlabel('n')
    ax8.set_ylabel('h[n]')
    ax8.grid(True, alpha=0.3)
    
    ax9 = plt.subplot(3, 4, 11)
    ax9.plot(n, signal, 'b-', alpha=0.3, label='Original')
    # Trim smoothed signal for comparison
    ax9.plot(np.arange(len(smoothed)), smoothed, 'r-', linewidth=2, label='Smoothed')
    ax9.set_title('Smoothed Signal')
    ax9.set_xlabel('n')
    ax9.set_ylabel('Amplitude')
    ax9.legend()
    ax9.grid(True, alpha=0.3)
    
    # Example 4 - Edge detection
    ax10 = plt.subplot(3, 4, 4)
    ax10.stem(np.arange(len(step_signal)), step_signal, basefmt=' ', linefmt='C7-', markerfmt='C7o')
    ax10.set_title('Example 4: Step Signal')
    ax10.set_xlabel('n')
    ax10.set_ylabel('Amplitude')
    ax10.grid(True, alpha=0.3)
    
    ax11 = plt.subplot(3, 4, 8)
    ax11.stem(np.arange(len(edge_filter)), edge_filter, basefmt=' ', linefmt='C8-', markerfmt='C8o')
    ax11.set_title('Edge Detector [1, -1]')
    ax11.set_xlabel('n')
    ax11.set_ylabel('h[n]')
    ax11.grid(True, alpha=0.3)
    
    ax12 = plt.subplot(3, 4, 12)
    ax12.stem(np.arange(len(edges)), edges, basefmt=' ', linefmt='C9-', markerfmt='C9o')
    ax12.set_title('Detected Edge')
    ax12.set_xlabel('n')
    ax12.set_ylabel('Edge strength')
    ax12.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/manual_convolution.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ Convolution visualization saved")


def demonstrate_cross_correlation():
    """Demonstrate cross-correlation implementation"""
    
    print("\n" + "=" * 80)
    print("CROSS-CORRELATION IMPLEMENTATION")
    print("=" * 80)
    
    mcc = ManualCrossCorrelation()
    
    # Example 1: Basic cross-correlation
    print("\n1. BASIC CROSS-CORRELATION")
    print("-" * 80)
    x1 = np.array([1, 2, 3, 4])
    y1 = np.array([1, 2, 1])
    
    R_xy1 = mcc.cross_correlate(x1, y1)
    
    print(f"Signal x: {x1}")
    print(f"Signal y: {y1}")
    print(f"Cross-correlation R_xy: {R_xy1}")
    print(f"Peak at lag: {np.argmax(R_xy1) - (len(y1) - 1)}")
    
    # Verify with NumPy correlate
    R_xy1_numpy = np.correlate(x1, y1, mode='full')
    print(f"NumPy correlate: {R_xy1_numpy}")
    print(f"Results match: {np.allclose(R_xy1, R_xy1_numpy)}")
    
    # Example 2: Auto-correlation
    print("\n" + "=" * 80)
    print("2. AUTO-CORRELATION")
    print("-" * 80)
    x2 = np.array([1, 2, 3, 2, 1])
    
    R_xx2 = mcc.auto_correlate(x2)
    
    print(f"Signal x: {x2}")
    print(f"Auto-correlation R_xx: {R_xx2}")
    print(f"Maximum at center (lag=0): {R_xx2[len(x2)-1]:.4f}")
    print(f"Symmetry: R_xx is symmetric around center")
    
    # Example 3: Detecting signal in noise
    print("\n" + "=" * 80)
    print("3. SIGNAL DETECTION IN NOISE")
    print("-" * 80)
    
    # Create template signal
    template = np.array([1, 2, 3, 2, 1])
    
    # Create longer signal with template embedded
    np.random.seed(42)
    noise_level = 0.5
    signal_length = 50
    signal = noise_level * np.random.randn(signal_length)
    
    # Embed template at position 20
    embed_position = 20
    signal[embed_position:embed_position+len(template)] += template
    
    print(f"Template: {template}")
    print(f"Signal length: {signal_length}")
    print(f"Template embedded at position: {embed_position}")
    print(f"Noise level: {noise_level}")
    
    # Cross-correlate
    R_detect = mcc.cross_correlate(signal, template)
    detected_position = np.argmax(R_detect) - (len(template) - 1)
    
    print(f"\nCross-correlation peak at: {detected_position}")
    print(f"Detection successful: {abs(detected_position - embed_position) <= 1}")
    
    # Example 4: Normalized cross-correlation
    print("\n" + "=" * 80)
    print("4. NORMALIZED CROSS-CORRELATION")
    print("-" * 80)
    
    x4a = np.array([1, 2, 3, 4, 5])
    x4b = np.array([2, 4, 6, 8, 10])  # Scaled version
    x4c = np.array([5, 4, 3, 2, 1])   # Reversed
    
    R_norm_ab = mcc.normalized_cross_correlation(x4a, x4b)
    R_norm_ac = mcc.normalized_cross_correlation(x4a, x4c)
    
    print(f"Signal A: {x4a}")
    print(f"Signal B: {x4b} (scaled version of A)")
    print(f"Signal C: {x4c} (reversed A)")
    
    print(f"\nNormalized correlation A with B:")
    print(f"  Maximum: {np.max(R_norm_ab):.4f}")
    print(f"  (Should be ~1 for similar signals)")
    
    print(f"\nNormalized correlation A with C:")
    print(f"  Maximum: {np.max(np.abs(R_norm_ac)):.4f}")
    
    # Example 5: Time delay estimation
    print("\n" + "=" * 80)
    print("5. TIME DELAY ESTIMATION")
    print("-" * 80)
    
    # Create original signal
    n5 = np.arange(50)
    original = np.sin(2 * np.pi * 0.1 * n5)
    
    # Create delayed version
    delay = 5
    delayed = np.concatenate([np.zeros(delay), original[:-delay]])
    
    print(f"Original signal: sine wave")
    print(f"Actual delay: {delay} samples")
    
    # Estimate delay using cross-correlation
    R_delay = mcc.cross_correlate(original, delayed)
    estimated_delay = np.argmax(R_delay) - (len(delayed) - 1)
    
    print(f"Estimated delay: {estimated_delay} samples")
    print(f"Estimation error: {abs(estimated_delay - delay)} samples")
    
    # Visualization
    fig2 = plt.figure(figsize=(16, 12))
    fig2.suptitle('Cross-Correlation Implementation', fontsize=14, fontweight='bold')
    
    # Example 1
    ax1 = plt.subplot(3, 4, 1)
    ax1.stem(np.arange(len(x1)), x1, basefmt=' ', linefmt='C0-', markerfmt='C0o')
    ax1.set_title('Signal x')
    ax1.set_xlabel('n')
    ax1.set_ylabel('x[n]')
    ax1.grid(True, alpha=0.3)
    
    ax2 = plt.subplot(3, 4, 2)
    ax2.stem(np.arange(len(y1)), y1, basefmt=' ', linefmt='C1-', markerfmt='C1o')
    ax2.set_title('Signal y')
    ax2.set_xlabel('n')
    ax2.set_ylabel('y[n]')
    ax2.grid(True, alpha=0.3)
    
    lags1 = np.arange(len(R_xy1)) - (len(y1) - 1)
    ax3 = plt.subplot(3, 4, 3)
    ax3.stem(lags1, R_xy1, basefmt=' ', linefmt='C2-', markerfmt='C2o')
    ax3.set_title('Cross-correlation R_xy')
    ax3.set_xlabel('Lag m')
    ax3.set_ylabel('R_xy[m]')
    ax3.axvline(x=0, color='r', linestyle='--', alpha=0.5)
    ax3.grid(True, alpha=0.3)
    
    # Example 2
    ax4 = plt.subplot(3, 4, 5)
    ax4.stem(np.arange(len(x2)), x2, basefmt=' ', linefmt='C3-', markerfmt='C3o')
    ax4.set_title('Signal x')
    ax4.set_xlabel('n')
    ax4.set_ylabel('x[n]')
    ax4.grid(True, alpha=0.3)
    
    lags2 = np.arange(len(R_xx2)) - (len(x2) - 1)
    ax5 = plt.subplot(3, 4, 6)
    ax5.stem(lags2, R_xx2, basefmt=' ', linefmt='C4-', markerfmt='C4o')
    ax5.set_title('Auto-correlation R_xx')
    ax5.set_xlabel('Lag m')
    ax5.set_ylabel('R_xx[m]')
    ax5.axvline(x=0, color='r', linestyle='--', alpha=0.5)
    ax5.grid(True, alpha=0.3)
    
    # Example 3
    ax6 = plt.subplot(3, 4, 7)
    ax6.plot(np.arange(len(signal)), signal, 'b-', linewidth=1, alpha=0.6)
    ax6.axvspan(embed_position, embed_position+len(template), alpha=0.2, color='red', 
                label='Template location')
    ax6.set_title('Signal with Embedded Template')
    ax6.set_xlabel('n')
    ax6.set_ylabel('Amplitude')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    
    ax7 = plt.subplot(3, 4, 8)
    ax7.stem(np.arange(len(template)), template, basefmt=' ', linefmt='C5-', markerfmt='C5o')
    ax7.set_title('Template Signal')
    ax7.set_xlabel('n')
    ax7.set_ylabel('Amplitude')
    ax7.grid(True, alpha=0.3)
    
    lags_detect = np.arange(len(R_detect)) - (len(template) - 1)
    ax8 = plt.subplot(3, 4, 9)
    ax8.plot(lags_detect, R_detect, 'g-', linewidth=2)
    ax8.axvline(x=detected_position, color='r', linestyle='--', 
                label=f'Detected at {detected_position}')
    ax8.set_title('Cross-correlation for Detection')
    ax8.set_xlabel('Lag m')
    ax8.set_ylabel('R[m]')
    ax8.legend()
    ax8.grid(True, alpha=0.3)
    
    # Example 4
    ax9 = plt.subplot(3, 4, 4)
    ax9.stem(np.arange(len(x4a)), x4a, basefmt=' ', linefmt='C6-', markerfmt='C6o', label='A')
    ax9.stem(np.arange(len(x4b)), x4b, basefmt=' ', linefmt='C7-', markerfmt='C7o', label='B (scaled)')
    ax9.set_title('Signals A and B')
    ax9.set_xlabel('n')
    ax9.set_ylabel('Amplitude')
    ax9.legend()
    ax9.grid(True, alpha=0.3)
    
    lags_norm = np.arange(len(R_norm_ab)) - (len(x4b) - 1)
    ax10 = plt.subplot(3, 4, 10)
    ax10.plot(lags_norm, R_norm_ab, 'b-', linewidth=2, label='Norm. corr. A-B')
    ax10.axhline(y=1, color='r', linestyle='--', alpha=0.5)
    ax10.axhline(y=-1, color='r', linestyle='--', alpha=0.5)
    ax10.set_title('Normalized Cross-correlation')
    ax10.set_xlabel('Lag m')
    ax10.set_ylabel('ρ[m]')
    ax10.set_ylim([-1.5, 1.5])
    ax10.legend()
    ax10.grid(True, alpha=0.3)
    
    # Example 5
    ax11 = plt.subplot(3, 4, 11)
    ax11.plot(n5, original, 'b-', label='Original', linewidth=2)
    ax11.plot(n5, delayed, 'r--', label=f'Delayed by {delay}', linewidth=2)
    ax11.set_title('Delay Estimation')
    ax11.set_xlabel('n')
    ax11.set_ylabel('Amplitude')
    ax11.legend()
    ax11.grid(True, alpha=0.3)
    
    lags_delay = np.arange(len(R_delay)) - (len(delayed) - 1)
    ax12 = plt.subplot(3, 4, 12)
    ax12.plot(lags_delay, R_delay, 'g-', linewidth=2)
    ax12.axvline(x=estimated_delay, color='r', linestyle='--', 
                 label=f'Estimated delay: {estimated_delay}')
    ax12.set_title('Cross-correlation')
    ax12.set_xlabel('Lag m')
    ax12.set_ylabel('R[m]')
    ax12.legend()
    ax12.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/cross_correlation.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ Cross-correlation visualization saved")
    
    print("\n" + "=" * 80)
    print("KEY DIFFERENCES: CONVOLUTION VS CROSS-CORRELATION")
    print("=" * 80)
    print("Convolution:       y[n] = Σ x[k] · h[n-k]  (one signal is flipped)")
    print("Cross-correlation: R[m] = Σ x[n] · y[n+m]  (no flipping)")
    print("\nApplications:")
    print("  Convolution: Filtering, system response")
    print("  Cross-correlation: Signal detection, pattern matching, delay estimation")
    print("=" * 80)


if __name__ == "__main__":
    demonstrate_manual_convolution()
    demonstrate_cross_correlation()
    plt.show()
