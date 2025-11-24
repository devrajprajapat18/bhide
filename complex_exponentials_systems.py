"""
Complex Exponentials and System Response Analysis
Task 2: Complex exponentials (real/imaginary parts) and impulse/step response
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

class ComplexSignals:
    """Class for complex exponential signal generation"""
    
    @staticmethod
    def complex_exponential(n, omega, amplitude=1, phase=0):
        """
        Complex Exponential Signal: x[n] = A·e^(j(ωn + φ))
        
        Using Euler's formula: e^(jθ) = cos(θ) + j·sin(θ)
        
        Args:
            n: array of sample indices
            omega: angular frequency (radians per sample)
            amplitude: signal amplitude
            phase: phase shift in radians
        Returns:
            complex exponential signal array
        """
        return amplitude * np.exp(1j * (omega * n + phase))
    
    @staticmethod
    def extract_real_imaginary(complex_signal):
        """
        Extract real and imaginary parts of complex signal
        
        Args:
            complex_signal: complex array
        Returns:
            tuple of (real_part, imaginary_part)
        """
        return np.real(complex_signal), np.imag(complex_signal)
    
    @staticmethod
    def get_magnitude_phase(complex_signal):
        """
        Extract magnitude and phase of complex signal
        
        Args:
            complex_signal: complex array
        Returns:
            tuple of (magnitude, phase)
        """
        return np.abs(complex_signal), np.angle(complex_signal)


class SystemResponse:
    """Class for system response calculations"""
    
    @staticmethod
    def impulse_response(h, impulse_index=0):
        """
        Impulse response: Output when input is unit impulse
        For LTI system with impulse response h[n]
        
        Args:
            h: system impulse response vector
            impulse_index: position of impulse
        Returns:
            output signal
        """
        # Create impulse signal
        impulse = np.zeros(len(h))
        if impulse_index < len(h):
            impulse[impulse_index] = 1
        
        # For impulse input, output = impulse response
        return h.copy()
    
    @staticmethod
    def step_response(h):
        """
        Step response: Output when input is unit step
        y[n] = Σ(k=0 to n) h[k] for n ≥ 0
        
        Args:
            h: system impulse response vector
        Returns:
            step response signal
        """
        return np.cumsum(h)
    
    @staticmethod
    def system_output(x, h):
        """
        Calculate system output using convolution
        y[n] = x[n] * h[n]
        
        Args:
            x: input signal
            h: system impulse response
        Returns:
            output signal
        """
        return np.convolve(x, h, mode='full')


def demonstrate_complex_exponentials():
    """Demonstrate complex exponential signals"""
    
    print("=" * 80)
    print("COMPLEX EXPONENTIAL SIGNALS")
    print("=" * 80)
    
    # Parameters
    N = 100
    n = np.arange(N)
    cs = ComplexSignals()
    
    # Example 1: Basic complex exponential
    print("\n1. BASIC COMPLEX EXPONENTIAL")
    print("-" * 80)
    omega1 = 2 * np.pi * 5 / 100  # 5 cycles in 100 samples
    x1 = cs.complex_exponential(n, omega1)
    real1, imag1 = cs.extract_real_imaginary(x1)
    mag1, phase1 = cs.get_magnitude_phase(x1)
    
    print(f"Signal: x[n] = e^(j·ω·n)")
    print(f"  ω = 2π·5/100 = {omega1:.4f} rad/sample")
    print(f"  Frequency = 5 cycles in 100 samples")
    print(f"\nEuler's Formula: e^(jθ) = cos(θ) + j·sin(θ)")
    print(f"\nAt n=0:")
    print(f"  x[0] = {x1[0]:.4f}")
    print(f"  Real part: {real1[0]:.4f}")
    print(f"  Imaginary part: {imag1[0]:.4f}")
    print(f"  Magnitude: {mag1[0]:.4f}")
    print(f"  Phase: {phase1[0]:.4f} rad")
    
    # Example 2: Complex exponential with phase
    print("\n2. COMPLEX EXPONENTIAL WITH PHASE SHIFT")
    print("-" * 80)
    phase_shift = np.pi / 4  # 45 degrees
    x2 = cs.complex_exponential(n, omega1, phase=phase_shift)
    real2, imag2 = cs.extract_real_imaginary(x2)
    
    print(f"Signal: x[n] = e^(j(ωn + π/4))")
    print(f"  Phase shift: π/4 radians (45°)")
    print(f"\nAt n=0:")
    print(f"  x[0] = {x2[0]:.4f}")
    print(f"  Real part: {real2[0]:.4f}")
    print(f"  Imaginary part: {imag2[0]:.4f}")
    
    # Example 3: Growing/Decaying complex exponential
    print("\n3. GROWING AND DECAYING COMPLEX EXPONENTIALS")
    print("-" * 80)
    n_short = np.arange(50)
    
    # Growing: x[n] = e^((σ + jω)n) where σ > 0
    sigma_grow = 0.05
    x_grow = np.exp((sigma_grow + 1j*omega1) * n_short)
    real_grow, imag_grow = cs.extract_real_imaginary(x_grow)
    mag_grow, _ = cs.get_magnitude_phase(x_grow)
    
    print(f"Growing: x[n] = e^((0.05 + j·ω)·n)")
    print(f"  Real part growth: {sigma_grow} nepers/sample")
    print(f"  Magnitude at n=0: {mag_grow[0]:.4f}")
    print(f"  Magnitude at n=49: {mag_grow[-1]:.4f}")
    
    # Decaying: x[n] = e^((σ + jω)n) where σ < 0
    sigma_decay = -0.05
    x_decay = np.exp((sigma_decay + 1j*omega1) * n_short)
    real_decay, imag_decay = cs.extract_real_imaginary(x_decay)
    mag_decay, _ = cs.get_magnitude_phase(x_decay)
    
    print(f"\nDecaying: x[n] = e^((-0.05 + j·ω)·n)")
    print(f"  Real part decay: {sigma_decay} nepers/sample")
    print(f"  Magnitude at n=0: {mag_decay[0]:.4f}")
    print(f"  Magnitude at n=49: {mag_decay[-1]:.4f}")
    
    # Visualization Part 1: Basic complex exponentials
    fig1 = plt.figure(figsize=(16, 10))
    fig1.suptitle('Complex Exponential Signals', fontsize=14, fontweight='bold')
    
    # Plot 1: Real and Imaginary parts
    ax1 = plt.subplot(3, 3, 1)
    ax1.plot(n[:50], real1[:50], 'b-', label='Real part', linewidth=2)
    ax1.plot(n[:50], imag1[:50], 'r-', label='Imaginary part', linewidth=2)
    ax1.set_title('Real and Imaginary Parts of e^(jωn)')
    ax1.set_xlabel('n')
    ax1.set_ylabel('Amplitude')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Magnitude and Phase
    ax2 = plt.subplot(3, 3, 2)
    ax2.plot(n[:50], mag1[:50], 'g-', label='Magnitude', linewidth=2)
    ax2.set_title('Magnitude of e^(jωn)')
    ax2.set_xlabel('n')
    ax2.set_ylabel('|x[n]|')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    ax3 = plt.subplot(3, 3, 3)
    ax3.plot(n[:50], phase1[:50], 'm-', label='Phase', linewidth=2)
    ax3.set_title('Phase of e^(jωn)')
    ax3.set_xlabel('n')
    ax3.set_ylabel('∠x[n] (rad)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 3: Complex plane representation
    ax4 = plt.subplot(3, 3, 4)
    ax4.plot(real1[:20], imag1[:20], 'bo-', markersize=4, linewidth=1)
    ax4.plot([0, real1[0]], [0, imag1[0]], 'r-', linewidth=2, label='n=0')
    ax4.set_title('Complex Plane (first 20 samples)')
    ax4.set_xlabel('Real')
    ax4.set_ylabel('Imaginary')
    ax4.axis('equal')
    ax4.grid(True, alpha=0.3)
    ax4.legend()
    
    # Plot 4: 3D spiral representation
    ax5 = plt.subplot(3, 3, 5, projection='3d')
    ax5.plot(n[:50], real1[:50], imag1[:50], 'b-', linewidth=2)
    ax5.set_title('3D Helix Representation')
    ax5.set_xlabel('n (time)')
    ax5.set_ylabel('Real')
    ax5.set_zlabel('Imaginary')
    
    # Plot 5: Phase shifted signal
    ax6 = plt.subplot(3, 3, 6)
    ax6.plot(n[:50], real1[:50], 'b-', label='No phase shift', linewidth=2, alpha=0.5)
    ax6.plot(n[:50], real2[:50], 'r-', label='π/4 phase shift', linewidth=2)
    ax6.set_title('Effect of Phase Shift')
    ax6.set_xlabel('n')
    ax6.set_ylabel('Real part')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    
    # Plot 6: Growing exponential
    ax7 = plt.subplot(3, 3, 7)
    ax7.plot(n_short, real_grow, 'b-', label='Real', linewidth=2)
    ax7.plot(n_short, imag_grow, 'r-', label='Imaginary', linewidth=2)
    ax7.plot(n_short, mag_grow, 'g--', label='Magnitude', linewidth=2)
    ax7.set_title('Growing Complex Exponential')
    ax7.set_xlabel('n')
    ax7.set_ylabel('Amplitude')
    ax7.legend()
    ax7.grid(True, alpha=0.3)
    
    # Plot 7: Decaying exponential
    ax8 = plt.subplot(3, 3, 8)
    ax8.plot(n_short, real_decay, 'b-', label='Real', linewidth=2)
    ax8.plot(n_short, imag_decay, 'r-', label='Imaginary', linewidth=2)
    ax8.plot(n_short, mag_decay, 'g--', label='Magnitude', linewidth=2)
    ax8.set_title('Decaying Complex Exponential')
    ax8.set_xlabel('n')
    ax8.set_ylabel('Amplitude')
    ax8.legend()
    ax8.grid(True, alpha=0.3)
    
    # Plot 8: Multiple frequencies
    ax9 = plt.subplot(3, 3, 9)
    omega_low = 2 * np.pi * 2 / 100
    omega_high = 2 * np.pi * 10 / 100
    x_low = cs.complex_exponential(n, omega_low)
    x_high = cs.complex_exponential(n, omega_high)
    ax9.plot(n[:50], np.real(x_low[:50]), 'b-', label='ω = 2π·2/100', linewidth=2)
    ax9.plot(n[:50], np.real(x_high[:50]), 'r-', label='ω = 2π·10/100', linewidth=2)
    ax9.set_title('Different Frequencies')
    ax9.set_xlabel('n')
    ax9.set_ylabel('Real part')
    ax9.legend()
    ax9.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/complex_exponentials.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ Complex exponentials visualization saved")


def demonstrate_system_response():
    """Demonstrate impulse and step response of systems"""
    
    print("\n" + "=" * 80)
    print("SYSTEM IMPULSE AND STEP RESPONSE")
    print("=" * 80)
    
    sr = SystemResponse()
    
    # System 1: Simple moving average (FIR filter)
    print("\n1. MOVING AVERAGE SYSTEM (FIR)")
    print("-" * 80)
    h1 = np.array([0.25, 0.25, 0.25, 0.25])
    print(f"Impulse response h[n] = {h1}")
    print(f"System: 4-point moving average filter")
    
    impulse_resp1 = sr.impulse_response(h1)
    step_resp1 = sr.step_response(h1)
    
    print(f"\nImpulse Response (output for δ[n]):")
    print(f"  h[n] = {impulse_resp1}")
    print(f"\nStep Response (output for u[n]):")
    print(f"  y[n] = {step_resp1}")
    print(f"  Final value: {step_resp1[-1]:.4f}")
    
    # System 2: First-order IIR system
    print("\n2. FIRST-ORDER EXPONENTIAL (IIR-like)")
    print("-" * 80)
    n2 = np.arange(20)
    a = 0.8
    h2 = a ** n2
    print(f"Impulse response: h[n] = {a}^n for n ≥ 0")
    print(f"  First 10 samples: {h2[:10]}")
    
    step_resp2 = sr.step_response(h2)
    print(f"\nStep Response:")
    print(f"  First 10 samples: {step_resp2[:10]}")
    print(f"  Value at n=19: {step_resp2[-1]:.4f}")
    print(f"  Theoretical steady-state: 1/(1-a) = {1/(1-a):.4f}")
    
    # System 3: Differentiator
    print("\n3. DIFFERENTIATOR SYSTEM")
    print("-" * 80)
    h3 = np.array([1, -1])
    print(f"Impulse response: h[n] = [1, -1]")
    print(f"System: Computes x[n] - x[n-1] (first difference)")
    
    impulse_resp3 = sr.impulse_response(h3)
    step_resp3 = sr.step_response(h3)
    
    print(f"\nImpulse Response:")
    print(f"  h[n] = {impulse_resp3}")
    print(f"\nStep Response:")
    print(f"  y[n] = {step_resp3}")
    
    # System 4: Two-vector example
    print("\n4. SYSTEM WITH TWO VECTORS")
    print("-" * 80)
    h4 = np.array([1, 2, 1])
    print(f"Vector 1 (Impulse Response): {h4}")
    
    x4 = np.array([1, 1, 1, 1, 1])
    print(f"Vector 2 (Input Signal): {x4}")
    
    # Impulse response (already given)
    print(f"\nImpulse Response h[n]: {h4}")
    
    # Step response
    step_resp4 = sr.step_response(h4)
    print(f"Step Response: {step_resp4}")
    
    # Output for given input
    y4 = sr.system_output(x4, h4)
    print(f"Output for input {x4}:")
    print(f"  y[n] = {y4}")
    
    # Visualization
    fig2 = plt.figure(figsize=(16, 10))
    fig2.suptitle('System Impulse and Step Response', fontsize=14, fontweight='bold')
    
    # System 1: Moving Average
    ax1 = plt.subplot(3, 4, 1)
    ax1.stem(np.arange(len(h1)), h1, basefmt=' ', linefmt='C0-', markerfmt='C0o')
    ax1.set_title('System 1: Impulse Response h[n]')
    ax1.set_xlabel('n')
    ax1.set_ylabel('h[n]')
    ax1.grid(True, alpha=0.3)
    
    ax2 = plt.subplot(3, 4, 2)
    ax2.stem(np.arange(len(step_resp1)), step_resp1, basefmt=' ', linefmt='C1-', markerfmt='C1o')
    ax2.set_title('System 1: Step Response')
    ax2.set_xlabel('n')
    ax2.set_ylabel('y[n]')
    ax2.grid(True, alpha=0.3)
    
    # System 2: Exponential
    ax3 = plt.subplot(3, 4, 3)
    ax3.stem(n2, h2, basefmt=' ', linefmt='C2-', markerfmt='C2o')
    ax3.set_title('System 2: Impulse Response (0.8)^n')
    ax3.set_xlabel('n')
    ax3.set_ylabel('h[n]')
    ax3.grid(True, alpha=0.3)
    
    ax4 = plt.subplot(3, 4, 4)
    ax4.stem(n2, step_resp2, basefmt=' ', linefmt='C3-', markerfmt='C3o')
    ax4.axhline(y=1/(1-a), color='r', linestyle='--', label=f'Steady-state: {1/(1-a):.2f}')
    ax4.set_title('System 2: Step Response')
    ax4.set_xlabel('n')
    ax4.set_ylabel('y[n]')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # System 3: Differentiator
    ax5 = plt.subplot(3, 4, 5)
    ax5.stem(np.arange(len(h3)), h3, basefmt=' ', linefmt='C4-', markerfmt='C4o')
    ax5.set_title('System 3: Impulse Response [1,-1]')
    ax5.set_xlabel('n')
    ax5.set_ylabel('h[n]')
    ax5.grid(True, alpha=0.3)
    
    ax6 = plt.subplot(3, 4, 6)
    ax6.stem(np.arange(len(step_resp3)), step_resp3, basefmt=' ', linefmt='C5-', markerfmt='C5o')
    ax6.set_title('System 3: Step Response')
    ax6.set_xlabel('n')
    ax6.set_ylabel('y[n]')
    ax6.grid(True, alpha=0.3)
    
    # System 4: Two vectors
    ax7 = plt.subplot(3, 4, 9)
    ax7.stem(np.arange(len(h4)), h4, basefmt=' ', linefmt='C6-', markerfmt='C6o')
    ax7.set_title('System 4: Impulse Response [1,2,1]')
    ax7.set_xlabel('n')
    ax7.set_ylabel('h[n]')
    ax7.grid(True, alpha=0.3)
    
    ax8 = plt.subplot(3, 4, 10)
    ax8.stem(np.arange(len(step_resp4)), step_resp4, basefmt=' ', linefmt='C7-', markerfmt='C7o')
    ax8.set_title('System 4: Step Response')
    ax8.set_xlabel('n')
    ax8.set_ylabel('y[n]')
    ax8.grid(True, alpha=0.3)
    
    ax9 = plt.subplot(3, 4, 11)
    ax9.stem(np.arange(len(x4)), x4, basefmt=' ', linefmt='C8-', markerfmt='C8o')
    ax9.set_title('Input Signal')
    ax9.set_xlabel('n')
    ax9.set_ylabel('x[n]')
    ax9.grid(True, alpha=0.3)
    
    ax10 = plt.subplot(3, 4, 12)
    ax10.stem(np.arange(len(y4)), y4, basefmt=' ', linefmt='C9-', markerfmt='C9o')
    ax10.set_title('Output Signal y = x * h')
    ax10.set_xlabel('n')
    ax10.set_ylabel('y[n]')
    ax10.grid(True, alpha=0.3)
    
    # Additional comparison
    ax11 = plt.subplot(3, 4, 7)
    unit_impulse = np.zeros(10)
    unit_impulse[0] = 1
    unit_step = np.ones(10)
    ax11.stem(np.arange(10), unit_impulse, basefmt=' ', linefmt='b-', 
              markerfmt='bo', label='δ[n]')
    ax11.stem(np.arange(10), unit_step, basefmt=' ', linefmt='r-', 
              markerfmt='ro', label='u[n]')
    ax11.set_title('Input Signals')
    ax11.set_xlabel('n')
    ax11.set_ylabel('Amplitude')
    ax11.legend()
    ax11.grid(True, alpha=0.3)
    
    ax12 = plt.subplot(3, 4, 8)
    ax12.text(0.5, 0.7, 'Key Relationships:', ha='center', fontsize=12, fontweight='bold')
    ax12.text(0.5, 0.5, 'Step Response = Cumulative sum of Impulse Response', ha='center')
    ax12.text(0.5, 0.3, 'y[n] = Σ(k=0 to n) h[k]', ha='center', fontsize=10, style='italic')
    ax12.text(0.5, 0.1, 'Impulse Response = Derivative of Step Response', ha='center')
    ax12.axis('off')
    
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/system_response.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ System response visualization saved")
    
    print("\n" + "=" * 80)
    print("KEY CONCEPTS")
    print("=" * 80)
    print("1. Complex Exponential: e^(jωn) = cos(ωn) + j·sin(ωn)")
    print("2. Impulse Response h[n]: System's output to δ[n]")
    print("3. Step Response: System's output to u[n] = Σh[k]")
    print("4. LTI Systems are completely characterized by h[n]")
    print("=" * 80)


if __name__ == "__main__":
    demonstrate_complex_exponentials()
    demonstrate_system_response()
    plt.show()
