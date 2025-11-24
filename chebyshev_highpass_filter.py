"""
Chebyshev Type-1 IIR High-Pass Filter Design
Complete implementation with analysis and visualization
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.fft import fft, fftfreq

class ChebyshevType1HighPassFilter:
    """
    Design and analyze Chebyshev Type-1 IIR High-Pass Filters
    
    Chebyshev Type-1 characteristics:
    - Equiripple passband
    - Monotonic stopband
    - Steeper rolloff than Butterworth
    - Ripple controlled by epsilon parameter
    """
    
    def __init__(self, order, ripple_db, cutoff_freq, fs):
        """
        Initialize Chebyshev Type-1 high-pass filter
        
        Args:
            order: Filter order (higher = steeper rolloff)
            ripple_db: Passband ripple in dB (typically 0.1 to 3 dB)
            cutoff_freq: Cutoff frequency in Hz
            fs: Sampling frequency in Hz
        """
        self.order = order
        self.ripple_db = ripple_db
        self.cutoff_freq = cutoff_freq
        self.fs = fs
        
        # Design the filter
        self.design_filter()
        
    def design_filter(self):
        """
        Design Chebyshev Type-1 high-pass filter
        Uses scipy.signal.cheby1 for design
        """
        # Normalize cutoff frequency (0 to 1, where 1 is Nyquist)
        nyquist = self.fs / 2
        normalized_cutoff = self.cutoff_freq / nyquist
        
        # Design the filter
        # Returns: b, a coefficients for transfer function H(z) = B(z)/A(z)
        self.b, self.a = signal.cheby1(
            N=self.order,
            rp=self.ripple_db,
            Wn=normalized_cutoff,
            btype='high',
            analog=False,
            output='ba'
        )
        
        # Get zeros, poles, and gain (zpk form)
        self.zeros, self.poles, self.gain = signal.cheby1(
            N=self.order,
            rp=self.ripple_db,
            Wn=normalized_cutoff,
            btype='high',
            analog=False,
            output='zpk'
        )
        
        # Get second-order sections (SOS) for numerical stability
        self.sos = signal.cheby1(
            N=self.order,
            rp=self.ripple_db,
            Wn=normalized_cutoff,
            btype='high',
            analog=False,
            output='sos'
        )
        
    def frequency_response(self, n_points=8192):
        """
        Compute frequency response H(e^jω)
        
        Args:
            n_points: Number of frequency points
        Returns:
            frequencies: Frequency array in Hz
            H: Complex frequency response
        """
        w, H = signal.freqz(self.b, self.a, worN=n_points, fs=self.fs)
        return w, H
    
    def frequency_response_sos(self, n_points=8192):
        """
        Compute frequency response using SOS (more numerically stable)
        """
        w, H = signal.sosfreqz(self.sos, worN=n_points, fs=self.fs)
        return w, H
    
    def group_delay(self, n_points=8192):
        """
        Compute group delay
        Group delay = -dφ/dω where φ is phase
        """
        w, gd = signal.group_delay((self.b, self.a), w=n_points, fs=self.fs)
        return w, gd
    
    def impulse_response(self, n_samples=100):
        """
        Compute impulse response h[n]
        """
        # Create impulse signal
        impulse = np.zeros(n_samples)
        impulse[0] = 1.0
        
        # Filter the impulse
        h = signal.lfilter(self.b, self.a, impulse)
        n = np.arange(n_samples)
        
        return n, h
    
    def step_response(self, n_samples=100):
        """
        Compute step response
        """
        # Create step signal
        step = np.ones(n_samples)
        
        # Filter the step
        s = signal.lfilter(self.b, self.a, step)
        n = np.arange(n_samples)
        
        return n, s
    
    def filter_signal(self, input_signal):
        """
        Apply filter to input signal
        
        Args:
            input_signal: Input signal array
        Returns:
            Filtered signal
        """
        # Use SOS for better numerical stability
        return signal.sosfilt(self.sos, input_signal)
    
    def get_filter_info(self):
        """
        Return formatted filter information
        """
        info = []
        info.append("=" * 80)
        info.append("CHEBYSHEV TYPE-1 IIR HIGH-PASS FILTER")
        info.append("=" * 80)
        
        info.append(f"\nFilter Specifications:")
        info.append(f"  Order: {self.order}")
        info.append(f"  Passband ripple: {self.ripple_db} dB")
        info.append(f"  Cutoff frequency: {self.cutoff_freq} Hz")
        info.append(f"  Sampling frequency: {self.fs} Hz")
        info.append(f"  Normalized cutoff: {self.cutoff_freq / (self.fs/2):.4f} (of Nyquist)")
        
        info.append(f"\nTransfer Function Coefficients:")
        info.append(f"  Numerator (b): {self.b}")
        info.append(f"  Denominator (a): {self.a}")
        
        info.append(f"\nPoles ({len(self.poles)}):")
        for i, pole in enumerate(self.poles):
            mag = np.abs(pole)
            angle = np.angle(pole)
            info.append(f"  p{i+1} = {pole:.6f}, |p| = {mag:.6f}, ∠p = {np.degrees(angle):.2f}°")
        
        info.append(f"\nZeros ({len(self.zeros)}):")
        for i, zero in enumerate(self.zeros):
            mag = np.abs(zero)
            angle = np.angle(zero)
            info.append(f"  z{i+1} = {zero:.6f}, |z| = {mag:.6f}, ∠z = {np.degrees(angle):.2f}°")
        
        info.append(f"\nSystem Gain: {self.gain:.6f}")
        
        # Check stability
        pole_mags = np.abs(self.poles)
        stable = np.all(pole_mags < 1.0)
        info.append(f"\nStability: {'STABLE' if stable else 'UNSTABLE'}")
        info.append(f"  Max pole magnitude: {np.max(pole_mags):.6f}")
        
        info.append("=" * 80)
        
        return "\n".join(info)


def design_multiple_filters():
    """
    Design and compare multiple Chebyshev Type-1 high-pass filters
    """
    
    print("=" * 80)
    print("CHEBYSHEV TYPE-1 IIR HIGH-PASS FILTER DESIGN")
    print("=" * 80)
    
    # Sampling frequency
    fs = 1000  # 1000 Hz
    
    # Example 1: Low-order filter
    print("\n" + "=" * 80)
    print("EXAMPLE 1: 4th ORDER FILTER")
    print("=" * 80)
    
    filter1 = ChebyshevType1HighPassFilter(
        order=4,
        ripple_db=0.5,
        cutoff_freq=100,  # 100 Hz cutoff
        fs=fs
    )
    print(filter1.get_filter_info())
    
    # Example 2: Higher order filter
    print("\n" + "=" * 80)
    print("EXAMPLE 2: 8th ORDER FILTER (STEEPER ROLLOFF)")
    print("=" * 80)
    
    filter2 = ChebyshevType1HighPassFilter(
        order=8,
        ripple_db=0.5,
        cutoff_freq=100,
        fs=fs
    )
    print(filter2.get_filter_info())
    
    # Example 3: Different ripple
    print("\n" + "=" * 80)
    print("EXAMPLE 3: HIGHER RIPPLE (1 dB)")
    print("=" * 80)
    
    filter3 = ChebyshevType1HighPassFilter(
        order=6,
        ripple_db=1.0,
        cutoff_freq=100,
        fs=fs
    )
    print(filter3.get_filter_info())
    
    # Example 4: Very low ripple
    print("\n" + "=" * 80)
    print("EXAMPLE 4: VERY LOW RIPPLE (0.1 dB)")
    print("=" * 80)
    
    filter4 = ChebyshevType1HighPassFilter(
        order=6,
        ripple_db=0.1,
        cutoff_freq=100,
        fs=fs
    )
    print(filter4.get_filter_info())
    
    # Create comprehensive visualization
    fig = plt.figure(figsize=(20, 14))
    fig.suptitle('Chebyshev Type-1 IIR High-Pass Filter Analysis', 
                 fontsize=16, fontweight='bold')
    
    filters = [
        (filter1, "Order 4, 0.5 dB ripple", 'C0'),
        (filter2, "Order 8, 0.5 dB ripple", 'C1'),
        (filter3, "Order 6, 1.0 dB ripple", 'C2'),
        (filter4, "Order 6, 0.1 dB ripple", 'C3')
    ]
    
    # 1. Magnitude Response (Linear scale)
    ax1 = plt.subplot(4, 3, 1)
    for filt, label, color in filters:
        w, H = filt.frequency_response()
        mag = np.abs(H)
        ax1.plot(w, mag, color=color, linewidth=2, label=label)
    ax1.axvline(x=100, color='r', linestyle='--', alpha=0.5, label='Cutoff (100 Hz)')
    ax1.axhline(y=1.0, color='k', linestyle=':', alpha=0.3)
    ax1.set_xlabel('Frequency (Hz)')
    ax1.set_ylabel('Magnitude')
    ax1.set_title('Magnitude Response (Linear)')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)
    ax1.set_xlim([0, 500])
    
    # 2. Magnitude Response (dB scale)
    ax2 = plt.subplot(4, 3, 2)
    for filt, label, color in filters:
        w, H = filt.frequency_response()
        mag_db = 20 * np.log10(np.abs(H) + 1e-10)
        ax2.plot(w, mag_db, color=color, linewidth=2, label=label)
    ax2.axvline(x=100, color='r', linestyle='--', alpha=0.5, label='Cutoff')
    ax2.axhline(y=-3, color='k', linestyle=':', alpha=0.3, label='-3 dB')
    ax2.set_xlabel('Frequency (Hz)')
    ax2.set_ylabel('Magnitude (dB)')
    ax2.set_title('Magnitude Response (dB)')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)
    ax2.set_xlim([0, 500])
    ax2.set_ylim([-80, 5])
    
    # 3. Phase Response
    ax3 = plt.subplot(4, 3, 3)
    for filt, label, color in filters:
        w, H = filt.frequency_response()
        phase = np.angle(H)
        ax3.plot(w, phase, color=color, linewidth=2, label=label)
    ax3.axvline(x=100, color='r', linestyle='--', alpha=0.5)
    ax3.set_xlabel('Frequency (Hz)')
    ax3.set_ylabel('Phase (radians)')
    ax3.set_title('Phase Response')
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=8)
    ax3.set_xlim([0, 500])
    
    # 4. Passband Detail (Linear)
    ax4 = plt.subplot(4, 3, 4)
    for filt, label, color in filters:
        w, H = filt.frequency_response()
        mag = np.abs(H)
        ax4.plot(w, mag, color=color, linewidth=2, label=label)
    ax4.axhline(y=1.0, color='k', linestyle=':', alpha=0.3)
    ax4.axhline(y=1.0 - 10**(-0.5/20), color='g', linestyle='--', alpha=0.3, label='0.5 dB down')
    ax4.axhline(y=1.0 - 10**(-1.0/20), color='orange', linestyle='--', alpha=0.3, label='1.0 dB down')
    ax4.set_xlabel('Frequency (Hz)')
    ax4.set_ylabel('Magnitude')
    ax4.set_title('Passband Detail (showing ripple)')
    ax4.grid(True, alpha=0.3)
    ax4.legend(fontsize=8)
    ax4.set_xlim([100, 500])
    ax4.set_ylim([0.85, 1.05])
    
    # 5. Stopband Detail (dB)
    ax5 = plt.subplot(4, 3, 5)
    for filt, label, color in filters:
        w, H = filt.frequency_response()
        mag_db = 20 * np.log10(np.abs(H) + 1e-10)
        ax5.plot(w, mag_db, color=color, linewidth=2, label=label)
    ax5.axvline(x=100, color='r', linestyle='--', alpha=0.5)
    ax5.set_xlabel('Frequency (Hz)')
    ax5.set_ylabel('Magnitude (dB)')
    ax5.set_title('Stopband Detail')
    ax5.grid(True, alpha=0.3)
    ax5.legend(fontsize=8)
    ax5.set_xlim([0, 150])
    ax5.set_ylim([-80, 5])
    
    # 6. Group Delay
    ax6 = plt.subplot(4, 3, 6)
    for filt, label, color in filters:
        w, gd = filt.group_delay()
        ax6.plot(w, gd, color=color, linewidth=2, label=label)
    ax6.axvline(x=100, color='r', linestyle='--', alpha=0.5)
    ax6.set_xlabel('Frequency (Hz)')
    ax6.set_ylabel('Group Delay (samples)')
    ax6.set_title('Group Delay')
    ax6.grid(True, alpha=0.3)
    ax6.legend(fontsize=8)
    ax6.set_xlim([0, 500])
    
    # 7-10. Pole-Zero Plots
    for idx, (filt, label, color) in enumerate(filters):
        ax = plt.subplot(4, 3, 7 + idx)
        
        # Unit circle
        theta = np.linspace(0, 2*np.pi, 100)
        ax.plot(np.cos(theta), np.sin(theta), 'k--', linewidth=1, alpha=0.5)
        
        # Poles
        ax.plot(np.real(filt.poles), np.imag(filt.poles), 'rx', 
               markersize=10, markeredgewidth=2, label='Poles')
        
        # Zeros
        ax.plot(np.real(filt.zeros), np.imag(filt.zeros), 'go', 
               markersize=10, markerfacecolor='white', markeredgewidth=2, label='Zeros')
        
        ax.axhline(y=0, color='k', linewidth=0.5)
        ax.axvline(x=0, color='k', linewidth=0.5)
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('Real')
        ax.set_ylabel('Imaginary')
        ax.set_title(f'Pole-Zero: {label}', fontsize=10)
        ax.legend(fontsize=8)
        ax.axis('equal')
        ax.set_xlim([-1.5, 1.5])
        ax.set_ylim([-1.5, 1.5])
    
    # 11. Impulse Response
    ax11 = plt.subplot(4, 3, 11)
    for filt, label, color in filters:
        n, h = filt.impulse_response(100)
        ax11.plot(n, h, color=color, linewidth=2, label=label, alpha=0.8)
    ax11.set_xlabel('Sample (n)')
    ax11.set_ylabel('Amplitude')
    ax11.set_title('Impulse Response')
    ax11.grid(True, alpha=0.3)
    ax11.legend(fontsize=8)
    ax11.set_xlim([0, 100])
    
    # 12. Step Response
    ax12 = plt.subplot(4, 3, 12)
    for filt, label, color in filters:
        n, s = filt.step_response(100)
        ax12.plot(n, s, color=color, linewidth=2, label=label, alpha=0.8)
    ax12.set_xlabel('Sample (n)')
    ax12.set_ylabel('Amplitude')
    ax12.set_title('Step Response')
    ax12.grid(True, alpha=0.3)
    ax12.legend(fontsize=8)
    ax12.set_xlim([0, 100])
    
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/chebyshev_highpass_analysis.png', 
                dpi=300, bbox_inches='tight')
    print("\n✓ Comprehensive analysis saved")
    
    return filter1, filter2, filter3, filter4


def demonstrate_filter_application():
    """
    Demonstrate filter application to real signals
    """
    
    print("\n" + "=" * 80)
    print("FILTER APPLICATION DEMONSTRATION")
    print("=" * 80)
    
    # Sampling parameters
    fs = 1000  # 1000 Hz
    duration = 2.0  # 2 seconds
    t = np.linspace(0, duration, int(fs * duration), endpoint=False)
    
    # Create test signal: sum of multiple frequencies
    # Low frequency components (to be removed)
    low_freq1 = 20  # Hz
    low_freq2 = 50  # Hz
    # High frequency components (to be kept)
    high_freq1 = 150  # Hz
    high_freq2 = 250  # Hz
    
    clean_signal = (
        0.8 * np.sin(2 * np.pi * low_freq1 * t) +      # Low freq 1
        0.6 * np.sin(2 * np.pi * low_freq2 * t) +      # Low freq 2
        1.0 * np.sin(2 * np.pi * high_freq1 * t) +     # High freq 1
        0.7 * np.sin(2 * np.pi * high_freq2 * t)       # High freq 2
    )
    
    # Add noise
    noise = 0.2 * np.random.randn(len(t))
    noisy_signal = clean_signal + noise
    
    print(f"\nTest Signal:")
    print(f"  Duration: {duration} seconds")
    print(f"  Sampling rate: {fs} Hz")
    print(f"  Low frequency components: {low_freq1} Hz, {low_freq2} Hz (to be removed)")
    print(f"  High frequency components: {high_freq1} Hz, {high_freq2} Hz (to be kept)")
    
    # Design filter with cutoff at 100 Hz
    print(f"\nDesigning filter with cutoff at 100 Hz...")
    hpf = ChebyshevType1HighPassFilter(
        order=6,
        ripple_db=0.5,
        cutoff_freq=100,
        fs=fs
    )
    
    # Apply filter
    filtered_signal = hpf.filter_signal(noisy_signal)
    
    print(f"✓ Filter applied successfully")
    
    # Compute FFT for frequency analysis
    def compute_fft(signal, fs):
        N = len(signal)
        fft_vals = fft(signal)
        fft_freq = fftfreq(N, 1/fs)
        # Only positive frequencies
        pos_mask = fft_freq >= 0
        return fft_freq[pos_mask], np.abs(fft_vals[pos_mask]) / N
    
    freq_orig, fft_orig = compute_fft(noisy_signal, fs)
    freq_filt, fft_filt = compute_fft(filtered_signal, fs)
    
    # Create visualization
    fig = plt.figure(figsize=(18, 12))
    fig.suptitle('Chebyshev Type-1 High-Pass Filter Application', 
                 fontsize=16, fontweight='bold')
    
    # 1. Original Signal (Time Domain)
    ax1 = plt.subplot(3, 3, 1)
    ax1.plot(t[:500], noisy_signal[:500], 'b-', linewidth=1, alpha=0.7)
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Amplitude')
    ax1.set_title('Original Signal (with noise)')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([0, 0.5])
    
    # 2. Filtered Signal (Time Domain)
    ax2 = plt.subplot(3, 3, 2)
    ax2.plot(t[:500], filtered_signal[:500], 'r-', linewidth=1, alpha=0.7)
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Amplitude')
    ax2.set_title('Filtered Signal (high-pass)')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([0, 0.5])
    
    # 3. Comparison (zoomed)
    ax3 = plt.subplot(3, 3, 3)
    ax3.plot(t[:200], noisy_signal[:200], 'b-', linewidth=1.5, 
            alpha=0.6, label='Original')
    ax3.plot(t[:200], filtered_signal[:200], 'r-', linewidth=1.5, 
            alpha=0.8, label='Filtered')
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Amplitude')
    ax3.set_title('Comparison (zoomed)')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    ax3.set_xlim([0, 0.2])
    
    # 4. FFT of Original Signal
    ax4 = plt.subplot(3, 3, 4)
    ax4.plot(freq_orig, fft_orig, 'b-', linewidth=2)
    ax4.axvline(x=low_freq1, color='orange', linestyle='--', alpha=0.5, label=f'{low_freq1} Hz')
    ax4.axvline(x=low_freq2, color='orange', linestyle='--', alpha=0.5, label=f'{low_freq2} Hz')
    ax4.axvline(x=high_freq1, color='green', linestyle='--', alpha=0.5, label=f'{high_freq1} Hz')
    ax4.axvline(x=high_freq2, color='green', linestyle='--', alpha=0.5, label=f'{high_freq2} Hz')
    ax4.axvline(x=100, color='red', linestyle='-', linewidth=2, alpha=0.5, label='Cutoff (100 Hz)')
    ax4.set_xlabel('Frequency (Hz)')
    ax4.set_ylabel('Magnitude')
    ax4.set_title('Frequency Spectrum - Original')
    ax4.grid(True, alpha=0.3)
    ax4.legend(fontsize=8)
    ax4.set_xlim([0, 400])
    
    # 5. FFT of Filtered Signal
    ax5 = plt.subplot(3, 3, 5)
    ax5.plot(freq_filt, fft_filt, 'r-', linewidth=2)
    ax5.axvline(x=low_freq1, color='orange', linestyle='--', alpha=0.5)
    ax5.axvline(x=low_freq2, color='orange', linestyle='--', alpha=0.5)
    ax5.axvline(x=high_freq1, color='green', linestyle='--', alpha=0.5)
    ax5.axvline(x=high_freq2, color='green', linestyle='--', alpha=0.5)
    ax5.axvline(x=100, color='red', linestyle='-', linewidth=2, alpha=0.5, label='Cutoff')
    ax5.set_xlabel('Frequency (Hz)')
    ax5.set_ylabel('Magnitude')
    ax5.set_title('Frequency Spectrum - Filtered')
    ax5.grid(True, alpha=0.3)
    ax5.legend()
    ax5.set_xlim([0, 400])
    
    # 6. Filter Frequency Response
    ax6 = plt.subplot(3, 3, 6)
    w, H = hpf.frequency_response()
    mag_db = 20 * np.log10(np.abs(H) + 1e-10)
    ax6.plot(w, mag_db, 'k-', linewidth=2, label='Filter Response')
    ax6.axvline(x=low_freq1, color='orange', linestyle='--', alpha=0.5)
    ax6.axvline(x=low_freq2, color='orange', linestyle='--', alpha=0.5)
    ax6.axvline(x=high_freq1, color='green', linestyle='--', alpha=0.5)
    ax6.axvline(x=high_freq2, color='green', linestyle='--', alpha=0.5)
    ax6.axvline(x=100, color='red', linestyle='-', linewidth=2, alpha=0.5, label='Cutoff')
    ax6.axhline(y=-3, color='gray', linestyle=':', alpha=0.5, label='-3 dB')
    ax6.set_xlabel('Frequency (Hz)')
    ax6.set_ylabel('Magnitude (dB)')
    ax6.set_title('Filter Frequency Response')
    ax6.grid(True, alpha=0.3)
    ax6.legend()
    ax6.set_xlim([0, 400])
    ax6.set_ylim([-60, 5])
    
    # 7. Spectrogram - Original
    ax7 = plt.subplot(3, 3, 7)
    f, t_spec, Sxx = signal.spectrogram(noisy_signal, fs, nperseg=256)
    im1 = ax7.pcolormesh(t_spec, f, 10 * np.log10(Sxx + 1e-10), shading='gouraud', cmap='viridis')
    ax7.set_ylabel('Frequency (Hz)')
    ax7.set_xlabel('Time (s)')
    ax7.set_title('Spectrogram - Original')
    ax7.set_ylim([0, 400])
    plt.colorbar(im1, ax=ax7, label='Power (dB)')
    
    # 8. Spectrogram - Filtered
    ax8 = plt.subplot(3, 3, 8)
    f, t_spec, Sxx_filt = signal.spectrogram(filtered_signal, fs, nperseg=256)
    im2 = ax8.pcolormesh(t_spec, f, 10 * np.log10(Sxx_filt + 1e-10), shading='gouraud', cmap='viridis')
    ax8.set_ylabel('Frequency (Hz)')
    ax8.set_xlabel('Time (s)')
    ax8.set_title('Spectrogram - Filtered')
    ax8.set_ylim([0, 400])
    plt.colorbar(im2, ax=ax8, label='Power (dB)')
    
    # 9. Pole-Zero Plot
    ax9 = plt.subplot(3, 3, 9)
    theta = np.linspace(0, 2*np.pi, 100)
    ax9.plot(np.cos(theta), np.sin(theta), 'k--', linewidth=1.5, alpha=0.5, label='Unit Circle')
    ax9.plot(np.real(hpf.poles), np.imag(hpf.poles), 'rx', 
            markersize=12, markeredgewidth=2.5, label='Poles')
    ax9.plot(np.real(hpf.zeros), np.imag(hpf.zeros), 'go', 
            markersize=12, markerfacecolor='white', markeredgewidth=2.5, label='Zeros')
    ax9.axhline(y=0, color='k', linewidth=0.5)
    ax9.axvline(x=0, color='k', linewidth=0.5)
    ax9.grid(True, alpha=0.3)
    ax9.set_xlabel('Real')
    ax9.set_ylabel('Imaginary')
    ax9.set_title(f'Pole-Zero Plot\n(Order {hpf.order}, {hpf.ripple_db} dB ripple)')
    ax9.legend()
    ax9.axis('equal')
    ax9.set_xlim([-1.5, 1.5])
    ax9.set_ylim([-1.5, 1.5])
    
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/chebyshev_application.png', 
                dpi=300, bbox_inches='tight')
    print("✓ Filter application visualization saved")
    
    # Print attenuation analysis
    print(f"\nAttenuation Analysis:")
    print(f"  {low_freq1} Hz: {20*np.log10(fft_filt[np.argmin(np.abs(freq_filt - low_freq1))] / fft_orig[np.argmin(np.abs(freq_orig - low_freq1))] + 1e-10):.2f} dB")
    print(f"  {low_freq2} Hz: {20*np.log10(fft_filt[np.argmin(np.abs(freq_filt - low_freq2))] / fft_orig[np.argmin(np.abs(freq_orig - low_freq2))] + 1e-10):.2f} dB")
    print(f"  {high_freq1} Hz: {20*np.log10(fft_filt[np.argmin(np.abs(freq_filt - high_freq1))] / fft_orig[np.argmin(np.abs(freq_orig - high_freq1))] + 1e-10):.2f} dB")
    print(f"  {high_freq2} Hz: {20*np.log10(fft_filt[np.argmin(np.abs(freq_filt - high_freq2))] / fft_orig[np.argmin(np.abs(freq_orig - high_freq2))] + 1e-10):.2f} dB")


def compare_with_other_filters():
    """
    Compare Chebyshev Type-1 with Butterworth and Chebyshev Type-2
    """
    
    print("\n" + "=" * 80)
    print("FILTER COMPARISON: CHEBYSHEV TYPE-1 vs OTHERS")
    print("=" * 80)
    
    fs = 1000
    cutoff = 100
    order = 6
    
    # Design Chebyshev Type-1
    cheby1 = ChebyshevType1HighPassFilter(order, 0.5, cutoff, fs)
    
    # Design Butterworth (maximally flat passband)
    nyquist = fs / 2
    normalized_cutoff = cutoff / nyquist
    b_butter, a_butter = signal.butter(order, normalized_cutoff, btype='high')
    
    # Design Chebyshev Type-2 (equiripple stopband, monotonic passband)
    b_cheby2, a_cheby2 = signal.cheby2(order, 40, normalized_cutoff, btype='high')
    
    print(f"\nComparing three filter types:")
    print(f"  1. Butterworth (maximally flat passband)")
    print(f"  2. Chebyshev Type-1 (equiripple passband, 0.5 dB)")
    print(f"  3. Chebyshev Type-2 (equiripple stopband, 40 dB)")
    print(f"\nAll filters: Order {order}, Cutoff {cutoff} Hz")
    
    # Compute frequency responses
    w_cheby1, H_cheby1 = signal.freqz(cheby1.b, cheby1.a, worN=8192, fs=fs)
    w_butter, H_butter = signal.freqz(b_butter, a_butter, worN=8192, fs=fs)
    w_cheby2, H_cheby2 = signal.freqz(b_cheby2, a_cheby2, worN=8192, fs=fs)
    
    # Create comparison plot
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Filter Type Comparison: Butterworth vs Chebyshev Type-1 vs Type-2', 
                 fontsize=16, fontweight='bold')
    
    # 1. Magnitude Response (Linear)
    ax = axes[0, 0]
    ax.plot(w_butter, np.abs(H_butter), 'b-', linewidth=2, label='Butterworth', alpha=0.8)
    ax.plot(w_cheby1, np.abs(H_cheby1), 'r-', linewidth=2, label='Chebyshev Type-1', alpha=0.8)
    ax.plot(w_cheby2, np.abs(H_cheby2), 'g-', linewidth=2, label='Chebyshev Type-2', alpha=0.8)
    ax.axvline(x=cutoff, color='k', linestyle='--', alpha=0.5, label='Cutoff')
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Magnitude')
    ax.set_title('Magnitude Response (Linear Scale)')
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_xlim([0, 300])
    
    # 2. Magnitude Response (dB)
    ax = axes[0, 1]
    mag_db_butter = 20 * np.log10(np.abs(H_butter) + 1e-10)
    mag_db_cheby1 = 20 * np.log10(np.abs(H_cheby1) + 1e-10)
    mag_db_cheby2 = 20 * np.log10(np.abs(H_cheby2) + 1e-10)
    ax.plot(w_butter, mag_db_butter, 'b-', linewidth=2, label='Butterworth')
    ax.plot(w_cheby1, mag_db_cheby1, 'r-', linewidth=2, label='Chebyshev Type-1')
    ax.plot(w_cheby2, mag_db_cheby2, 'g-', linewidth=2, label='Chebyshev Type-2')
    ax.axvline(x=cutoff, color='k', linestyle='--', alpha=0.5)
    ax.axhline(y=-3, color='gray', linestyle=':', alpha=0.5, label='-3 dB')
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Magnitude (dB)')
    ax.set_title('Magnitude Response (dB Scale)')
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_xlim([0, 300])
    ax.set_ylim([-80, 5])
    
    # 3. Passband Detail
    ax = axes[0, 2]
    ax.plot(w_butter, np.abs(H_butter), 'b-', linewidth=2, label='Butterworth')
    ax.plot(w_cheby1, np.abs(H_cheby1), 'r-', linewidth=2, label='Chebyshev Type-1')
    ax.plot(w_cheby2, np.abs(H_cheby2), 'g-', linewidth=2, label='Chebyshev Type-2')
    ax.axhline(y=1.0, color='k', linestyle=':', alpha=0.3)
    ax.axhline(y=1.0 - 10**(-0.5/20), color='orange', linestyle='--', alpha=0.5, label='0.5 dB down')
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Magnitude')
    ax.set_title('Passband Detail (Ripple Comparison)')
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_xlim([100, 300])
    ax.set_ylim([0.85, 1.05])
    
    # 4. Stopband Detail
    ax = axes[1, 0]
    ax.plot(w_butter, mag_db_butter, 'b-', linewidth=2, label='Butterworth')
    ax.plot(w_cheby1, mag_db_cheby1, 'r-', linewidth=2, label='Chebyshev Type-1')
    ax.plot(w_cheby2, mag_db_cheby2, 'g-', linewidth=2, label='Chebyshev Type-2')
    ax.axvline(x=cutoff, color='k', linestyle='--', alpha=0.5, label='Cutoff')
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Magnitude (dB)')
    ax.set_title('Stopband Detail (Rolloff Comparison)')
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_xlim([0, 150])
    ax.set_ylim([-80, 5])
    
    # 5. Phase Response
    ax = axes[1, 1]
    phase_butter = np.angle(H_butter)
    phase_cheby1 = np.angle(H_cheby1)
    phase_cheby2 = np.angle(H_cheby2)
    ax.plot(w_butter, phase_butter, 'b-', linewidth=2, label='Butterworth')
    ax.plot(w_cheby1, phase_cheby1, 'r-', linewidth=2, label='Chebyshev Type-1')
    ax.plot(w_cheby2, phase_cheby2, 'g-', linewidth=2, label='Chebyshev Type-2')
    ax.axvline(x=cutoff, color='k', linestyle='--', alpha=0.5)
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Phase (radians)')
    ax.set_title('Phase Response')
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_xlim([0, 300])
    
    # 6. Group Delay
    ax = axes[1, 2]
    w_gd, gd_butter = signal.group_delay((b_butter, a_butter), w=8192, fs=fs)
    w_gd, gd_cheby1 = signal.group_delay((cheby1.b, cheby1.a), w=8192, fs=fs)
    w_gd, gd_cheby2 = signal.group_delay((b_cheby2, a_cheby2), w=8192, fs=fs)
    ax.plot(w_gd, gd_butter, 'b-', linewidth=2, label='Butterworth')
    ax.plot(w_gd, gd_cheby1, 'r-', linewidth=2, label='Chebyshev Type-1')
    ax.plot(w_gd, gd_cheby2, 'g-', linewidth=2, label='Chebyshev Type-2')
    ax.axvline(x=cutoff, color='k', linestyle='--', alpha=0.5)
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Group Delay (samples)')
    ax.set_title('Group Delay')
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_xlim([0, 300])
    ax.set_ylim([0, 50])
    
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/chebyshev_comparison.png', 
                dpi=300, bbox_inches='tight')
    print("✓ Filter comparison visualization saved")
    
    # Print comparison summary
    print("\n" + "=" * 80)
    print("COMPARISON SUMMARY")
    print("=" * 80)
    print("\nCharacteristics:")
    print("  Butterworth:")
    print("    - Maximally flat passband (no ripple)")
    print("    - Moderate rolloff")
    print("    - Best phase response (most linear)")
    print("\n  Chebyshev Type-1:")
    print("    - Equiripple passband (controlled ripple)")
    print("    - Steeper rolloff than Butterworth")
    print("    - Sharper transition band")
    print("\n  Chebyshev Type-2:")
    print("    - Monotonic passband (no ripple)")
    print("    - Equiripple stopband")
    print("    - Similar rolloff to Type-1")
    print("=" * 80)


def main():
    """Main execution function"""
    
    print("=" * 80)
    print("CHEBYSHEV TYPE-1 IIR HIGH-PASS FILTER DESIGN")
    print("Complete Design, Analysis, and Application")
    print("=" * 80)
    
    # Design multiple filters
    filter1, filter2, filter3, filter4 = design_multiple_filters()
    
    # Demonstrate filter application
    demonstrate_filter_application()
    
    # Compare with other filter types
    compare_with_other_filters()
    
    print("\n" + "=" * 80)
    print("KEY CONCEPTS - CHEBYSHEV TYPE-1 FILTERS")
    print("=" * 80)
    print("1. Equiripple passband with controlled ripple (epsilon parameter)")
    print("2. Monotonic stopband attenuation")
    print("3. Steeper rolloff than Butterworth (same order)")
    print("4. Trade-off: passband ripple for sharper cutoff")
    print("5. All zeros at z = -1 (Nyquist frequency) for high-pass")
    print("6. Poles inside unit circle (stable)")
    print("7. Higher order → steeper rolloff, more ripple periods")
    print("8. Higher ripple → steeper rolloff (same order)")
    print("=" * 80)
    
    print("\n✓ All visualizations and analysis complete!")


if __name__ == "__main__":
    main()
    plt.show()
