"""
Basic Signals Study - Digital Signal Processing
Demonstrates: Unit Impulse, Ramp, Unit Step, Exponential, Sine and Cosine signals
with given sampling frequency
"""

import numpy as np
import matplotlib.pyplot as plt

class SignalGenerator:
    """Class to generate various basic signals"""
    
    @staticmethod
    def unit_impulse(n, n0=0):
        """
        Unit Impulse (Delta) Signal: δ[n]
        δ[n] = 1 if n = n0, else 0
        
        Args:
            n: array of sample indices
            n0: position of impulse (default: 0)
        Returns:
            impulse signal array
        """
        impulse = np.zeros_like(n, dtype=float)
        impulse[n == n0] = 1
        return impulse
    
    @staticmethod
    def unit_step(n, n0=0):
        """
        Unit Step Signal: u[n]
        u[n] = 1 if n >= n0, else 0
        
        Args:
            n: array of sample indices
            n0: starting position (default: 0)
        Returns:
            step signal array
        """
        return np.where(n >= n0, 1, 0).astype(float)
    
    @staticmethod
    def ramp(n, n0=0):
        """
        Ramp Signal: r[n]
        r[n] = n if n >= n0, else 0
        
        Args:
            n: array of sample indices
            n0: starting position (default: 0)
        Returns:
            ramp signal array
        """
        return np.where(n >= n0, n - n0, 0).astype(float)
    
    @staticmethod
    def exponential(n, a, n0=0):
        """
        Exponential Signal: x[n] = a^n for n >= n0
        
        Args:
            n: array of sample indices
            a: base of exponential
            n0: starting position (default: 0)
        Returns:
            exponential signal array
        """
        signal = np.zeros_like(n, dtype=float)
        mask = n >= n0
        signal[mask] = a ** (n[mask] - n0)
        return signal
    
    @staticmethod
    def discrete_sine(n, frequency, sampling_freq, phase=0, amplitude=1):
        """
        Discrete Sine Signal: x[n] = A * sin(2πfn/fs + φ)
        
        Args:
            n: array of sample indices
            frequency: signal frequency in Hz
            sampling_freq: sampling frequency in Hz
            phase: phase shift in radians (default: 0)
            amplitude: signal amplitude (default: 1)
        Returns:
            discrete sine signal array
        """
        return amplitude * np.sin(2 * np.pi * frequency * n / sampling_freq + phase)
    
    @staticmethod
    def discrete_cosine(n, frequency, sampling_freq, phase=0, amplitude=1):
        """
        Discrete Cosine Signal: x[n] = A * cos(2πfn/fs + φ)
        
        Args:
            n: array of sample indices
            frequency: signal frequency in Hz
            sampling_freq: sampling frequency in Hz
            phase: phase shift in radians (default: 0)
            amplitude: signal amplitude (default: 1)
        Returns:
            discrete cosine signal array
        """
        return amplitude * np.cos(2 * np.pi * frequency * n / sampling_freq + phase)


def demonstrate_basic_signals():
    """Demonstrate all basic signals with detailed analysis"""
    
    print("=" * 80)
    print("BASIC SIGNALS STUDY - DIGITAL SIGNAL PROCESSING")
    print("=" * 80)
    
    # Create figure for all signals
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle('Basic Discrete-Time Signals', fontsize=16, fontweight='bold')
    
    # Parameters
    n_range = np.arange(-10, 31)
    sg = SignalGenerator()
    
    # 1. UNIT IMPULSE SIGNAL
    print("\n1. UNIT IMPULSE (DELTA) SIGNAL")
    print("-" * 80)
    impulse = sg.unit_impulse(n_range, n0=0)
    print(f"Definition: δ[n] = 1 if n=0, else 0")
    print(f"Properties:")
    print(f"  - Discrete representation of instantaneous event")
    print(f"  - Used as identity element for convolution")
    print(f"  - Sum of all samples: {np.sum(impulse)}")
    
    ax1 = plt.subplot(3, 3, 1)
    ax1.stem(n_range, impulse, basefmt=' ', linefmt='C0-', markerfmt='C0o')
    ax1.set_title('Unit Impulse: δ[n]', fontweight='bold')
    ax1.set_xlabel('n')
    ax1.set_ylabel('δ[n]')
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=0, color='k', linewidth=0.5)
    ax1.axvline(x=0, color='k', linewidth=0.5)
    
    # 2. UNIT STEP SIGNAL
    print("\n2. UNIT STEP SIGNAL")
    print("-" * 80)
    step = sg.unit_step(n_range, n0=0)
    print(f"Definition: u[n] = 1 if n≥0, else 0")
    print(f"Properties:")
    print(f"  - Represents switching on at n=0")
    print(f"  - δ[n] = u[n] - u[n-1]")
    print(f"  - u[n] = Σ(k=-∞ to n) δ[k]")
    print(f"  - Sum from n=0 to 30: {np.sum(step[n_range >= 0])}")
    
    ax2 = plt.subplot(3, 3, 2)
    ax2.stem(n_range, step, basefmt=' ', linefmt='C1-', markerfmt='C1o')
    ax2.set_title('Unit Step: u[n]', fontweight='bold')
    ax2.set_xlabel('n')
    ax2.set_ylabel('u[n]')
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=0, color='k', linewidth=0.5)
    ax2.axvline(x=0, color='k', linewidth=0.5)
    
    # 3. RAMP SIGNAL
    print("\n3. RAMP SIGNAL")
    print("-" * 80)
    ramp = sg.ramp(n_range, n0=0)
    print(f"Definition: r[n] = n if n≥0, else 0")
    print(f"Properties:")
    print(f"  - Linear increase with time")
    print(f"  - r[n] = n·u[n]")
    print(f"  - Integral of unit step")
    print(f"  - Value at n=30: {ramp[n_range == 30][0] if len(ramp[n_range == 30]) > 0 else 0}")
    
    ax3 = plt.subplot(3, 3, 3)
    ax3.stem(n_range, ramp, basefmt=' ', linefmt='C2-', markerfmt='C2o')
    ax3.set_title('Ramp: r[n] = n·u[n]', fontweight='bold')
    ax3.set_xlabel('n')
    ax3.set_ylabel('r[n]')
    ax3.grid(True, alpha=0.3)
    ax3.axhline(y=0, color='k', linewidth=0.5)
    ax3.axvline(x=0, color='k', linewidth=0.5)
    
    # 4. EXPONENTIAL SIGNALS
    print("\n4. EXPONENTIAL SIGNALS")
    print("-" * 80)
    
    # Growing exponential (a > 1)
    exp_growing = sg.exponential(n_range, a=1.1, n0=0)
    print(f"Growing Exponential: x[n] = (1.1)^n for n≥0")
    print(f"  - Base a = 1.1 > 1 → Growing")
    print(f"  - Value at n=10: {exp_growing[n_range == 10][0]:.4f}")
    
    ax4 = plt.subplot(3, 3, 4)
    ax4.stem(n_range, exp_growing, basefmt=' ', linefmt='C3-', markerfmt='C3o')
    ax4.set_title('Growing Exponential: (1.1)ⁿ·u[n]', fontweight='bold')
    ax4.set_xlabel('n')
    ax4.set_ylabel('x[n]')
    ax4.grid(True, alpha=0.3)
    ax4.axhline(y=0, color='k', linewidth=0.5)
    ax4.axvline(x=0, color='k', linewidth=0.5)
    
    # Decaying exponential (0 < a < 1)
    exp_decaying = sg.exponential(n_range, a=0.9, n0=0)
    print(f"\nDecaying Exponential: x[n] = (0.9)^n for n≥0")
    print(f"  - Base a = 0.9 < 1 → Decaying")
    print(f"  - Value at n=10: {exp_decaying[n_range == 10][0]:.4f}")
    
    ax5 = plt.subplot(3, 3, 5)
    ax5.stem(n_range, exp_decaying, basefmt=' ', linefmt='C4-', markerfmt='C4o')
    ax5.set_title('Decaying Exponential: (0.9)ⁿ·u[n]', fontweight='bold')
    ax5.set_xlabel('n')
    ax5.set_ylabel('x[n]')
    ax5.grid(True, alpha=0.3)
    ax5.axhline(y=0, color='k', linewidth=0.5)
    ax5.axvline(x=0, color='k', linewidth=0.5)
    
    # 5. DISCRETE SINE SIGNAL
    print("\n5. DISCRETE SINE SIGNAL")
    print("-" * 80)
    fs = 100  # Sampling frequency in Hz
    f_sine = 5  # Signal frequency in Hz
    n_sine = np.arange(0, 100)
    sine = sg.discrete_sine(n_sine, frequency=f_sine, sampling_freq=fs)
    
    print(f"Signal: x[n] = sin(2πfn/fs)")
    print(f"  - Signal frequency (f): {f_sine} Hz")
    print(f"  - Sampling frequency (fs): {fs} Hz")
    print(f"  - Samples per period: {fs/f_sine}")
    print(f"  - Period: {1/f_sine} seconds = {fs/f_sine} samples")
    print(f"  - Max value: {np.max(sine):.4f}")
    print(f"  - Min value: {np.min(sine):.4f}")
    
    ax6 = plt.subplot(3, 3, 6)
    ax6.stem(n_sine[:50], sine[:50], basefmt=' ', linefmt='C5-', markerfmt='C5o')
    ax6.set_title(f'Discrete Sine: sin(2π·{f_sine}·n/{fs})', fontweight='bold')
    ax6.set_xlabel('n')
    ax6.set_ylabel('x[n]')
    ax6.grid(True, alpha=0.3)
    ax6.axhline(y=0, color='k', linewidth=0.5)
    
    # 6. DISCRETE COSINE SIGNAL
    print("\n6. DISCRETE COSINE SIGNAL")
    print("-" * 80)
    f_cosine = 5
    cosine = sg.discrete_cosine(n_sine, frequency=f_cosine, sampling_freq=fs)
    
    print(f"Signal: x[n] = cos(2πfn/fs)")
    print(f"  - Signal frequency (f): {f_cosine} Hz")
    print(f"  - Sampling frequency (fs): {fs} Hz")
    print(f"  - Phase shift from sine: π/2 radians (90°)")
    print(f"  - Max value: {np.max(cosine):.4f}")
    print(f"  - Min value: {np.min(cosine):.4f}")
    
    ax7 = plt.subplot(3, 3, 7)
    ax7.stem(n_sine[:50], cosine[:50], basefmt=' ', linefmt='C6-', markerfmt='C6o')
    ax7.set_title(f'Discrete Cosine: cos(2π·{f_cosine}·n/{fs})', fontweight='bold')
    ax7.set_xlabel('n')
    ax7.set_ylabel('x[n]')
    ax7.grid(True, alpha=0.3)
    ax7.axhline(y=0, color='k', linewidth=0.5)
    
    # 7. MULTIPLE FREQUENCY SINE
    print("\n7. MULTIPLE FREQUENCY SIGNALS")
    print("-" * 80)
    f_high = 10
    sine_high = sg.discrete_sine(n_sine, frequency=f_high, sampling_freq=fs)
    
    print(f"High Frequency Sine: f = {f_high} Hz")
    print(f"  - Samples per period: {fs/f_high}")
    print(f"  - Nyquist frequency: {fs/2} Hz")
    print(f"  - Properly sampled? {f_high < fs/2}")
    
    ax8 = plt.subplot(3, 3, 8)
    ax8.stem(n_sine[:50], sine_high[:50], basefmt=' ', linefmt='C7-', markerfmt='C7o')
    ax8.set_title(f'Higher Frequency Sine: sin(2π·{f_high}·n/{fs})', fontweight='bold')
    ax8.set_xlabel('n')
    ax8.set_ylabel('x[n]')
    ax8.grid(True, alpha=0.3)
    ax8.axhline(y=0, color='k', linewidth=0.5)
    
    # 8. COMBINED SIGNAL
    print("\n8. COMPOSITE SIGNAL")
    print("-" * 80)
    composite = 0.5 * sine + 0.3 * cosine
    print(f"Signal: x[n] = 0.5·sin(2π·5·n/100) + 0.3·cos(2π·5·n/100)")
    print(f"  - Combination of sine and cosine")
    print(f"  - Max value: {np.max(composite):.4f}")
    print(f"  - Min value: {np.min(composite):.4f}")
    
    ax9 = plt.subplot(3, 3, 9)
    ax9.stem(n_sine[:50], composite[:50], basefmt=' ', linefmt='C8-', markerfmt='C8o')
    ax9.set_title('Composite: 0.5·sin + 0.3·cos', fontweight='bold')
    ax9.set_xlabel('n')
    ax9.set_ylabel('x[n]')
    ax9.grid(True, alpha=0.3)
    ax9.axhline(y=0, color='k', linewidth=0.5)
    
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/basic_signals.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ Visualization saved to 'basic_signals.png'")
    
    # Additional analysis: Sampling theorem demonstration
    print("\n" + "=" * 80)
    print("SAMPLING THEOREM DEMONSTRATION")
    print("=" * 80)
    
    fig2, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig2.suptitle('Nyquist Sampling Theorem', fontsize=14, fontweight='bold')
    
    # Properly sampled signal
    f_signal = 5  # 5 Hz
    fs_proper = 50  # 50 Hz (10 times signal frequency)
    n_proper = np.arange(0, 100)
    t_continuous = np.linspace(0, 100/fs_proper, 1000)
    
    sine_sampled = sg.discrete_sine(n_proper, f_signal, fs_proper)
    sine_continuous = np.sin(2 * np.pi * f_signal * t_continuous)
    
    axes[0, 0].plot(t_continuous, sine_continuous, 'b-', alpha=0.3, label='Continuous')
    axes[0, 0].stem(n_proper[:50]/fs_proper, sine_sampled[:50], basefmt=' ', 
                     linefmt='r-', markerfmt='ro', label='Sampled')
    axes[0, 0].set_title(f'Proper Sampling: fs={fs_proper}Hz > 2f={2*f_signal}Hz')
    axes[0, 0].set_xlabel('Time (s)')
    axes[0, 0].set_ylabel('Amplitude')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Undersampled signal (aliasing)
    fs_under = 8  # 8 Hz (less than 2*f for a 5 Hz signal)
    n_under = np.arange(0, 50)
    sine_undersampled = sg.discrete_sine(n_under, f_signal, fs_under)
    t_under = n_under / fs_under
    
    axes[0, 1].plot(t_continuous[:int(len(t_continuous)*0.6)], 
                    sine_continuous[:int(len(t_continuous)*0.6)], 'b-', alpha=0.3, label='Original 5Hz')
    axes[0, 1].stem(t_under[:40], sine_undersampled[:40], basefmt=' ',
                     linefmt='r-', markerfmt='ro', label='Undersampled')
    axes[0, 1].set_title(f'Undersampling: fs={fs_under}Hz < 2f={2*f_signal}Hz (Aliasing!)')
    axes[0, 1].set_xlabel('Time (s)')
    axes[0, 1].set_ylabel('Amplitude')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Nyquist rate sampling
    fs_nyquist = 2 * f_signal  # Exactly Nyquist rate
    n_nyquist = np.arange(0, 100)
    sine_nyquist = sg.discrete_sine(n_nyquist, f_signal, fs_nyquist)
    t_nyquist = n_nyquist / fs_nyquist
    
    axes[1, 0].plot(t_continuous, sine_continuous, 'b-', alpha=0.3, label='Continuous')
    axes[1, 0].stem(t_nyquist[:50], sine_nyquist[:50], basefmt=' ',
                     linefmt='g-', markerfmt='go', label='Nyquist sampling')
    axes[1, 0].set_title(f'Nyquist Rate: fs={fs_nyquist}Hz = 2f (Minimum)')
    axes[1, 0].set_xlabel('Time (s)')
    axes[1, 0].set_ylabel('Amplitude')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Oversampled signal
    fs_over = 100  # 100 Hz (20 times signal frequency)
    n_over = np.arange(0, 200)
    sine_oversampled = sg.discrete_sine(n_over, f_signal, fs_over)
    
    axes[1, 1].plot(t_continuous, sine_continuous, 'b-', alpha=0.3, label='Continuous')
    axes[1, 1].stem(n_over[:100]/fs_over, sine_oversampled[:100], basefmt=' ',
                     linefmt='m-', markerfmt='mo', label='Oversampled')
    axes[1, 1].set_title(f'Oversampling: fs={fs_over}Hz >> 2f={2*f_signal}Hz')
    axes[1, 1].set_xlabel('Time (s)')
    axes[1, 1].set_ylabel('Amplitude')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/sampling_theorem.png', dpi=300, bbox_inches='tight')
    print(f"✓ Sampling theorem visualization saved to 'sampling_theorem.png'")
    
    print("\n" + "=" * 80)
    print("KEY CONCEPTS SUMMARY")
    print("=" * 80)
    print("1. Unit Impulse: δ[n] - Basic building block of DSP")
    print("2. Unit Step: u[n] - Switching function")
    print("3. Ramp: r[n] - Linear growth")
    print("4. Exponential: aⁿ·u[n] - Growth (a>1) or decay (0<a<1)")
    print("5. Sine/Cosine: Periodic signals with frequency f")
    print("6. Nyquist Theorem: fs ≥ 2·fmax for proper sampling")
    print("=" * 80)


if __name__ == "__main__":
    demonstrate_basic_signals()
    plt.show()
