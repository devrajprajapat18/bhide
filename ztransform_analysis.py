import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from mpl_toolkits.mplot3d import Axes3D

class ZTransform:
    """Class for Z-transform computations and analysis"""
    
    def __init__(self, numerator, denominator):
        """
        Initialize Z-transform H(z) = N(z) / D(z)
        
        Args:
            numerator: coefficients of numerator polynomial (descending powers of z)
            denominator: coefficients of denominator polynomial (descending powers of z)
        
        Example:
            H(z) = (z + 2) / (z^2 - 1.5z + 0.5)
            numerator = [1, 2]
            denominator = [1, -1.5, 0.5]
        """
        self.num = np.array(numerator, dtype=complex)
        self.den = np.array(denominator, dtype=complex)
        
        # Compute poles and zeros
        self.zeros = self.compute_zeros()
        self.poles = self.compute_poles()
        
        # Determine ROC
        self.roc = self.determine_roc()
        
    def compute_zeros(self):
        """
        Compute zeros of the transfer function
        Zeros are roots of numerator polynomial
        """
        if len(self.num) > 1:
            return np.roots(self.num)
        else:
            return np.array([])
    
    def compute_poles(self):
        """
        Compute poles of the transfer function
        Poles are roots of denominator polynomial
        """
        if len(self.den) > 1:
            return np.roots(self.den)
        else:
            return np.array([])
    
    def determine_roc(self):
        """
        Determine Region of Convergence (ROC)
        Returns dictionary with ROC information
        """
        if len(self.poles) == 0:
            return {
                'type': 'entire_z_plane',
                'description': 'Entire z-plane (no poles)',
                'radius_inner': 0,
                'radius_outer': np.inf
            }
        
        pole_magnitudes = np.abs(self.poles)
        max_pole = np.max(pole_magnitudes)
        min_pole = np.min(pole_magnitudes)
        
        # For causal systems (typical): |z| > max(|poles|)
        return {
            'type': 'causal',
            'description': f'|z| > {max_pole:.4f} (outside largest pole)',
            'radius_inner': max_pole,
            'radius_outer': np.inf,
            'min_pole_mag': min_pole,
            'max_pole_mag': max_pole,
            'stable': max_pole < 1.0  # System is stable if all poles inside unit circle
        }
    
    def evaluate(self, z_values):
        """
        Evaluate H(z) at given z values
        
        Args:
            z_values: array of complex z values
        Returns:
            H(z) evaluated at each z value
        """
        H_z = np.zeros_like(z_values, dtype=complex)
        
        for i, z in enumerate(z_values):
            # Evaluate numerator
            num_val = np.polyval(self.num, z)
            # Evaluate denominator
            den_val = np.polyval(self.den, z)
            
            if np.abs(den_val) > 1e-10:
                H_z[i] = num_val / den_val
            else:
                H_z[i] = np.inf + 0j
        
        return H_z
    
    def frequency_response(self, N=512):
        """
        Compute frequency response H(e^jω)
        Evaluate on unit circle: z = e^jω
        
        Args:
            N: number of frequency points
        Returns:
            omega: frequency values (0 to π)
            H: frequency response
        """
        omega = np.linspace(0, np.pi, N)
        z = np.exp(1j * omega)
        H = self.evaluate(z)
        
        return omega, H
    
    def impulse_response(self, N=50):
        """
        Compute impulse response h[n] using inverse Z-transform
        For simple cases, use recursive difference equation
        
        Args:
            N: number of samples
        Returns:
            n: time indices
            h: impulse response samples
        """
        n = np.arange(N)
        h = np.zeros(N)
        
        # For causal LTI system: use difference equation
        # a[0]*y[n] + a[1]*y[n-1] + ... = b[0]*x[n] + b[1]*x[n-1] + ...
        
        # Normalize so a[0] = 1
        a = self.den / self.den[0]
        b = self.num / self.den[0]
        
        # Pad coefficients
        len_a = len(a)
        len_b = len(b)
        
        # Impulse input: x[0] = 1, x[n] = 0 for n > 0
        x = np.zeros(N)
        x[0] = 1.0
        
        # Compute output using difference equation
        for i in range(N):
            h[i] = 0
            
            # Add input terms (FIR part)
            for j in range(len_b):
                if i - j >= 0:
                    h[i] += b[j] * x[i - j]
            
            # Subtract feedback terms (IIR part)
            for j in range(1, len_a):
                if i - j >= 0:
                    h[i] -= a[j] * h[i - j]
        
        return n, h
    
    def step_response(self, N=50):
        """
        Compute step response using cumulative sum of impulse response
        
        Args:
            N: number of samples
        Returns:
            n: time indices
            s: step response samples
        """
        n, h = self.impulse_response(N)
        s = np.cumsum(h)
        return n, s
    
    def get_info(self):
        """Return formatted information about the system"""
        info = []
        info.append("=" * 70)
        info.append("Z-TRANSFORM ANALYSIS")
        info.append("=" * 70)
        
        # Transfer function
        info.append("\nTransfer Function:")
        info.append(f"  Numerator coefficients:   {self.num}")
        info.append(f"  Denominator coefficients: {self.den}")
        
        # Zeros
        info.append("\nZeros:")
        if len(self.zeros) > 0:
            for i, zero in enumerate(self.zeros):
                info.append(f"  z{i+1} = {zero:.4f}, |z{i+1}| = {np.abs(zero):.4f}")
        else:
            info.append("  No finite zeros")
        
        # Poles
        info.append("\nPoles:")
        if len(self.poles) > 0:
            for i, pole in enumerate(self.poles):
                info.append(f"  p{i+1} = {pole:.4f}, |p{i+1}| = {np.abs(pole):.4f}")
        else:
            info.append("  No finite poles")
        
        # ROC
        info.append("\nRegion of Convergence (ROC):")
        info.append(f"  {self.roc['description']}")
        
        # Stability
        if 'stable' in self.roc:
            info.append(f"\nSystem Stability:")
            if self.roc['stable']:
                info.append("  ✓ STABLE (all poles inside unit circle)")
            else:
                info.append("  ✗ UNSTABLE (poles outside unit circle)")
        
        info.append("=" * 70)
        
        return "\n".join(info)


def create_from_poles_zeros(zeros, poles, gain=1.0):
    """
    Create Z-transform from poles and zeros
    
    H(z) = K * (z - z1)(z - z2)... / (z - p1)(z - p2)...
    
    Args:
        zeros: array of zero locations
        poles: array of pole locations
        gain: system gain K
    Returns:
        ZTransform object
    """
    zeros = np.array(zeros, dtype=complex)
    poles = np.array(poles, dtype=complex)
    
    # Create numerator polynomial from zeros
    if len(zeros) > 0:
        num = np.poly(zeros) * gain
    else:
        num = np.array([gain])
    
    # Create denominator polynomial from poles
    if len(poles) > 0:
        den = np.poly(poles)
    else:
        den = np.array([1.0])
    
    return ZTransform(num, den)


def plot_pole_zero(zt, title="Pole-Zero Plot"):
    """
    Create pole-zero plot in z-plane
    
    Args:
        zt: ZTransform object
        title: plot title
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Plot unit circle
    theta = np.linspace(0, 2*np.pi, 100)
    unit_circle_x = np.cos(theta)
    unit_circle_y = np.sin(theta)
    ax.plot(unit_circle_x, unit_circle_y, 'k--', linewidth=1.5, label='Unit Circle')
    
    # Plot zeros (o)
    if len(zt.zeros) > 0:
        ax.plot(np.real(zt.zeros), np.imag(zt.zeros), 'go', 
                markersize=12, markerfacecolor='white', markeredgewidth=2,
                label=f'Zeros ({len(zt.zeros)})')
    
    # Plot poles (x)
    if len(zt.poles) > 0:
        ax.plot(np.real(zt.poles), np.imag(zt.poles), 'rx', 
                markersize=12, markeredgewidth=2,
                label=f'Poles ({len(zt.poles)})')
    
    # Plot ROC (shaded region for causal systems)
    if zt.roc['type'] == 'causal' and len(zt.poles) > 0:
        roc_radius = zt.roc['radius_inner']
        # Shade outside the largest pole
        theta_roc = np.linspace(0, 2*np.pi, 100)
        for r in np.linspace(roc_radius, 2.5, 10):
            ax.plot(r * np.cos(theta_roc), r * np.sin(theta_roc), 
                   'b-', alpha=0.05, linewidth=0.5)
        
        # Add ROC boundary circle
        ax.plot(roc_radius * np.cos(theta_roc), roc_radius * np.sin(theta_roc),
               'b--', linewidth=2, alpha=0.5, label=f'ROC boundary (r={roc_radius:.3f})')
    
    # Formatting
    ax.axhline(y=0, color='k', linewidth=0.5)
    ax.axvline(x=0, color='k', linewidth=0.5)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('Real Part', fontsize=12)
    ax.set_ylabel('Imaginary Part', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='upper right')
    ax.axis('equal')
    ax.set_xlim([-2.5, 2.5])
    ax.set_ylim([-2.5, 2.5])
    
    # Add stability annotation
    if 'stable' in zt.roc:
        stability_text = "STABLE" if zt.roc['stable'] else "UNSTABLE"
        color = 'green' if zt.roc['stable'] else 'red'
        ax.text(0.02, 0.98, stability_text, transform=ax.transAxes,
                fontsize=14, fontweight='bold', color=color,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    return fig, ax


def demonstrate_ztransform():
    """Demonstrate Z-transform computations"""
    
    print("=" * 80)
    print("Z-TRANSFORM COMPUTATION AND ANALYSIS")
    print("=" * 80)
    
    # Example 1: First-order system
    print("\n" + "=" * 80)
    print("EXAMPLE 1: FIRST-ORDER SYSTEM")
    print("=" * 80)
    print("\nH(z) = 1 / (z - 0.5)")
    print("Transfer function: H(z) = z^(-1) / (1 - 0.5z^(-1))")
    
    # H(z) = 1/(z - 0.5) = z^(-1)/(1 - 0.5z^(-1))
    num1 = [1]      # Numerator: 1
    den1 = [1, -0.5] # Denominator: z - 0.5
    
    zt1 = ZTransform(num1, den1)
    print(zt1.get_info())
    
    # Example 2: Second-order system
    print("\n" + "=" * 80)
    print("EXAMPLE 2: SECOND-ORDER SYSTEM (RESONATOR)")
    print("=" * 80)
    print("\nH(z) = (z^2) / (z^2 - 1.4z + 0.5)")
    print("Poles: complex conjugate pair (resonant system)")
    
    num2 = [1, 0, 0]           # z^2
    den2 = [1, -1.4, 0.5]      # z^2 - 1.4z + 0.5
    
    zt2 = ZTransform(num2, den2)
    print(zt2.get_info())
    
    # Example 3: System with zeros and poles
    print("\n" + "=" * 80)
    print("EXAMPLE 3: SYSTEM WITH ZEROS AND POLES")
    print("=" * 80)
    print("\nH(z) = (z + 0.5) / (z^2 - 0.8z + 0.15)")
    print("One zero, two poles")
    
    num3 = [1, 0.5]            # z + 0.5
    den3 = [1, -0.8, 0.15]     # z^2 - 0.8z + 0.15
    
    zt3 = ZTransform(num3, den3)
    print(zt3.get_info())
    
    # Example 4: Create from poles and zeros
    print("\n" + "=" * 80)
    print("EXAMPLE 4: CREATE FROM POLES AND ZEROS")
    print("=" * 80)
    
    zeros4 = [-0.5]           # One zero at z = -0.5
    poles4 = [0.8, 0.3]       # Two poles at z = 0.8 and z = 0.3
    gain4 = 2.0
    
    print(f"\nGiven:")
    print(f"  Zeros: {zeros4}")
    print(f"  Poles: {poles4}")
    print(f"  Gain: {gain4}")
    
    zt4 = create_from_poles_zeros(zeros4, poles4, gain4)
    print(zt4.get_info())
    
    # Example 5: Complex conjugate poles (resonator)
    print("\n" + "=" * 80)
    print("EXAMPLE 5: COMPLEX CONJUGATE POLES (BAND-PASS FILTER)")
    print("=" * 80)
    
    # Poles at r*e^(±jω)
    r = 0.9  # Radius (close to unit circle for narrow bandwidth)
    omega = np.pi / 4  # 45 degrees
    
    pole_conj = r * np.exp(1j * omega)
    poles5 = [pole_conj, np.conj(pole_conj)]
    zeros5 = [0]  # Zero at origin
    
    print(f"\nPoles (complex conjugate pair):")
    print(f"  p1 = {poles5[0]:.4f} = {r}∠{np.degrees(omega):.1f}°")
    print(f"  p2 = {poles5[1]:.4f} = {r}∠{-np.degrees(omega):.1f}°")
    print(f"  Magnitude: {r}")
    print(f"  Resonant frequency: {omega:.4f} rad/sample ({np.degrees(omega):.1f}°)")
    
    zt5 = create_from_poles_zeros(zeros5, poles5, gain=1.0)
    print(zt5.get_info())
    
    # Create comprehensive visualization
    fig = plt.figure(figsize=(18, 12))
    fig.suptitle('Z-Transform Analysis: Pole-Zero Plots and Frequency Responses', 
                 fontsize=16, fontweight='bold')
    
    systems = [
        (zt1, "First-Order System", 1),
        (zt2, "Second-Order Resonator", 2),
        (zt3, "System with Zero and Poles", 3),
        (zt4, "From Poles/Zeros", 4),
        (zt5, "Band-Pass Filter", 5)
    ]
    
    for zt, title, idx in systems:
        # Pole-zero plot
        ax1 = plt.subplot(3, 5, idx)
        
        # Plot unit circle
        theta = np.linspace(0, 2*np.pi, 100)
        ax1.plot(np.cos(theta), np.sin(theta), 'k--', linewidth=1, alpha=0.5)
        
        # Plot zeros
        if len(zt.zeros) > 0:
            ax1.plot(np.real(zt.zeros), np.imag(zt.zeros), 'go', 
                    markersize=10, markerfacecolor='white', markeredgewidth=2)
        
        # Plot poles
        if len(zt.poles) > 0:
            ax1.plot(np.real(zt.poles), np.imag(zt.poles), 'rx', 
                    markersize=10, markeredgewidth=2)
        
        ax1.axhline(y=0, color='k', linewidth=0.5)
        ax1.axvline(x=0, color='k', linewidth=0.5)
        ax1.grid(True, alpha=0.3)
        ax1.set_xlabel('Real')
        ax1.set_ylabel('Imag')
        ax1.set_title(title, fontsize=10, fontweight='bold')
        ax1.axis('equal')
        ax1.set_xlim([-1.5, 1.5])
        ax1.set_ylim([-1.5, 1.5])
        
        # Magnitude response
        ax2 = plt.subplot(3, 5, idx + 5)
        omega, H = zt.frequency_response(512)
        mag = np.abs(H)
        # Clip extremely large values for visualization
        mag = np.minimum(mag, 50)
        ax2.plot(omega/np.pi, 20*np.log10(mag + 1e-10), 'b-', linewidth=2)
        ax2.set_xlabel('Normalized Frequency (×π rad/sample)')
        ax2.set_ylabel('Magnitude (dB)')
        ax2.set_title('Frequency Response (Magnitude)')
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim([0, 1])
        
        # Phase response
        ax3 = plt.subplot(3, 5, idx + 10)
        phase = np.angle(H)
        ax3.plot(omega/np.pi, phase, 'r-', linewidth=2)
        ax3.set_xlabel('Normalized Frequency (×π rad/sample)')
        ax3.set_ylabel('Phase (radians)')
        ax3.set_title('Frequency Response (Phase)')
        ax3.grid(True, alpha=0.3)
        ax3.set_xlim([0, 1])
        ax3.set_ylim([-np.pi, np.pi])
    
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/ztransform_analysis.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ Z-transform analysis saved")
    
    # Additional detailed plots for Example 5 (Band-pass filter)
    fig2 = plt.figure(figsize=(14, 10))
    fig2.suptitle('Detailed Analysis: Band-Pass Filter (Complex Conjugate Poles)', 
                  fontsize=14, fontweight='bold')
    
    # Large pole-zero plot
    ax1 = plt.subplot(2, 2, 1)
    theta = np.linspace(0, 2*np.pi, 100)
    ax1.plot(np.cos(theta), np.sin(theta), 'k--', linewidth=2, label='Unit Circle')
    
    if len(zt5.zeros) > 0:
        ax1.plot(np.real(zt5.zeros), np.imag(zt5.zeros), 'go', 
                markersize=15, markerfacecolor='white', markeredgewidth=3,
                label='Zeros')
    
    ax1.plot(np.real(zt5.poles), np.imag(zt5.poles), 'rx', 
            markersize=15, markeredgewidth=3, label='Poles')
    
    # Add annotations
    for i, pole in enumerate(zt5.poles):
        ax1.annotate(f'p{i+1}', xy=(np.real(pole), np.imag(pole)),
                    xytext=(10, 10), textcoords='offset points',
                    fontsize=10, fontweight='bold')
    
    ax1.axhline(y=0, color='k', linewidth=0.5)
    ax1.axvline(x=0, color='k', linewidth=0.5)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlabel('Real Part', fontsize=12)
    ax1.set_ylabel('Imaginary Part', fontsize=12)
    ax1.set_title('Pole-Zero Plot', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.axis('equal')
    ax1.set_xlim([-1.5, 1.5])
    ax1.set_ylim([-1.5, 1.5])
    
    # Magnitude response
    ax2 = plt.subplot(2, 2, 2)
    omega, H = zt5.frequency_response(1024)
    mag = np.abs(H)
    ax2.plot(omega/np.pi, mag, 'b-', linewidth=2)
    omega_peak = omega[np.argmax(mag)]/np.pi
    ax2.axvline(x=omega_peak, 
               color='r', linestyle='--', label=f'Peak at {omega_peak:.3f}π')
    ax2.set_xlabel('Normalized Frequency (×π rad/sample)', fontsize=12)
    ax2.set_ylabel('Magnitude', fontsize=12)
    ax2.set_title('Magnitude Response', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    ax2.set_xlim([0, 1])
    
    # Impulse response
    ax3 = plt.subplot(2, 2, 3)
    n, h = zt5.impulse_response(50)
    ax3.stem(n, h, basefmt=' ', linefmt='b-', markerfmt='bo')
    ax3.set_xlabel('Sample (n)', fontsize=12)
    ax3.set_ylabel('h[n]', fontsize=12)
    ax3.set_title('Impulse Response', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # Step response
    ax4 = plt.subplot(2, 2, 4)
    n, s = zt5.step_response(50)
    ax4.stem(n, s, basefmt=' ', linefmt='g-', markerfmt='go')
    ax4.set_xlabel('Sample (n)', fontsize=12)
    ax4.set_ylabel('s[n]', fontsize=12)
    ax4.set_title('Step Response', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/ztransform_detailed.png', dpi=300, bbox_inches='tight')
    print(f"✓ Detailed band-pass filter analysis saved")
    
    print("\n" + "=" * 80)
    print("KEY CONCEPTS")
    print("=" * 80)
    print("1. Z-Transform: H(z) = Σ h[n]·z^(-n)")
    print("2. Poles: roots of denominator → system dynamics")
    print("3. Zeros: roots of numerator → frequency nulls")
    print("4. ROC: region where H(z) converges")
    print("5. Stability: all poles must be inside unit circle (|p| < 1)")
    print("6. Frequency Response: H(e^jω) evaluated on unit circle")
    print("=" * 80)


if __name__ == "__main__":
    demonstrate_ztransform()
    plt.show()
