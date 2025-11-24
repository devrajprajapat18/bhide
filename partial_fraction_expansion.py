
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import sympy as sp

class PartialFractionExpansion:
    """Class for partial fraction expansion of rational Z-transforms"""
    
    def __init__(self, numerator, denominator):
        """
        Initialize with transfer function H(z) = N(z) / D(z)
        
        Args:
            numerator: coefficients of numerator (descending powers)
            denominator: coefficients of denominator (descending powers)
        """
        self.num = np.array(numerator, dtype=float)
        self.den = np.array(denominator, dtype=float)
        
        # Compute partial fraction expansion
        self.residues, self.poles, self.direct_term = self.compute_expansion()
        
    def compute_expansion(self):
        """
        Compute partial fraction expansion using scipy.signal.residuez
        
        For H(z) = N(z)/D(z), finds:
        H(z) = Σ r[i]/(1 - p[i]·z^(-1)) + k(z)
        
        where r[i] are residues, p[i] are poles, k(z) is direct term
        
        Returns:
            residues, poles, direct_term
        """
        # Remove leading zeros from numerator
        num_trim = np.trim_zeros(self.num, 'f')
        den_trim = np.trim_zeros(self.den, 'f')
        
        if len(num_trim) == 0:
            num_trim = np.array([0.0])
        
        # Compute expansion
        try:
            r, p, k = signal.residuez(num_trim, den_trim)
            return r, p, k
        except Exception as e:
            print(f"Warning: Could not compute expansion: {e}")
            return np.array([]), np.array([]), np.array([])
    
    def get_expansion_string(self):
        """
        Return string representation of partial fraction expansion
        """
        result = "Partial Fraction Expansion:\n\nH(z) = "
        
        # Direct terms (if any)
        if len(self.direct_term) > 0 and np.any(self.direct_term != 0):
            terms = []
            for i, k in enumerate(self.direct_term):
                if abs(k) > 1e-10:
                    if i == 0:
                        terms.append(f"{k:.4f}")
                    else:
                        terms.append(f"{k:.4f}·z^(-{i})")
            if terms:
                result += " + ".join(terms)
        
        # Residue terms
        if len(self.residues) > 0:
            if len(self.direct_term) > 0 and np.any(self.direct_term != 0):
                result += " + "
            
            # Group residues by pole (for repeated poles)
            pole_groups = {}
            for i, (r, p) in enumerate(zip(self.residues, self.poles)):
                # Round pole for grouping
                p_rounded = np.round(p, 10)
                if p_rounded not in pole_groups:
                    pole_groups[p_rounded] = []
                pole_groups[p_rounded].append((r, p, i))
            
            terms = []
            for p_key, group in pole_groups.items():
                if len(group) == 1:
                    # Simple pole
                    r, p, i = group[0]
                    if abs(r) > 1e-10:
                        terms.append(f"{r:.4f} / (1 - {p:.4f}·z^(-1))")
                else:
                    # Repeated pole
                    for order, (r, p, i) in enumerate(group):
                        if abs(r) > 1e-10:
                            if order == 0:
                                terms.append(f"{r:.4f} / (1 - {p:.4f}·z^(-1))")
                            else:
                                terms.append(f"{r:.4f} / (1 - {p:.4f}·z^(-1))^{order+1}")
            
            result += " + ".join(terms)
        
        return result
    
    def get_time_domain_form(self):
        """
        Convert to time-domain inverse Z-transform
        For each term r/(1 - p·z^(-1)), inverse Z-transform is r·p^n·u[n]
        """
        result = "\nInverse Z-Transform (Time Domain):\n\nh[n] = "
        
        terms = []
        
        # Direct terms
        if len(self.direct_term) > 0:
            for i, k in enumerate(self.direct_term):
                if abs(k) > 1e-10:
                    if i == 0:
                        terms.append(f"{k:.4f}·δ[n]")
                    else:
                        terms.append(f"{k:.4f}·δ[n-{i}]")
        
        # Residue terms
        for i, (r, p) in enumerate(zip(self.residues, self.poles)):
            if abs(r) > 1e-10:
                if abs(p) > 1e-10:
                    terms.append(f"{r:.4f}·({p:.4f})^n·u[n]")
                else:
                    terms.append(f"{r:.4f}·δ[n]")
        
        result += " + ".join(terms) if terms else "0"
        
        return result
    
    def synthesize_impulse_response(self, N=50):
        """
        Synthesize impulse response from partial fraction expansion
        
        Args:
            N: number of samples
        Returns:
            n: time indices
            h: impulse response
        """
        n = np.arange(N)
        h = np.zeros(N, dtype=complex)  # Use complex array to handle all cases
        
        # Add direct terms (impulses)
        for i, k in enumerate(self.direct_term):
            if i < N:
                h[i] += k
        
        # Add residue terms (exponentials)
        for r, p in zip(self.residues, self.poles):
            h += r * (p ** n)
        
        return n, np.real(h)  # Return real part for real systems
    
    def get_info(self):
        """Return formatted information"""
        info = []
        info.append("=" * 80)
        info.append("PARTIAL FRACTION EXPANSION")
        info.append("=" * 80)
        
        info.append(f"\nOriginal Transfer Function:")
        info.append(f"  Numerator:   {self.num}")
        info.append(f"  Denominator: {self.den}")
        
        info.append(f"\nPoles: {self.poles}")
        info.append(f"Residues: {self.residues}")
        if len(self.direct_term) > 0:
            info.append(f"Direct terms: {self.direct_term}")
        
        info.append(f"\n{self.get_expansion_string()}")
        info.append(f"{self.get_time_domain_form()}")
        
        info.append("\n" + "=" * 80)
        
        return "\n".join(info)


def symbolic_partial_fractions(num_coeffs, den_coeffs):
    """
    Perform symbolic partial fraction expansion using SymPy
    
    Args:
        num_coeffs: numerator coefficients
        den_coeffs: denominator coefficients
    Returns:
        string representation of symbolic expansion
    """
    z = sp.Symbol('z')
    
    # Create polynomials
    num_poly = sum(c * z**i for i, c in enumerate(reversed(num_coeffs)))
    den_poly = sum(c * z**i for i, c in enumerate(reversed(den_coeffs)))
    
    # Create rational function
    H = num_poly / den_poly
    
    # Partial fraction expansion
    try:
        expanded = sp.apart(H, z)
        return str(expanded)
    except:
        return "Could not compute symbolic expansion"


def demonstrate_partial_fractions():
    """Demonstrate partial fraction expansion"""
    
    print("=" * 80)
    print("PARTIAL FRACTION EXPANSION OF Z-TRANSFORMS")
    print("=" * 80)
    
    # Example 1: Simple first-order poles
    print("\n" + "=" * 80)
    print("EXAMPLE 1: TWO DISTINCT FIRST-ORDER POLES")
    print("=" * 80)
    print("\nH(z) = (2z) / ((z - 0.5)(z - 0.8))")
    print("     = (2z) / (z^2 - 1.3z + 0.4)")
    
    num1 = [2, 0]           # 2z
    den1 = [1, -1.3, 0.4]   # z^2 - 1.3z + 0.4
    
    pfe1 = PartialFractionExpansion(num1, den1)
    print(pfe1.get_info())
    
    # Example 2: System with direct term
    print("\n" + "=" * 80)
    print("EXAMPLE 2: SYSTEM WITH DIRECT TERM (IMPROPER)")
    print("=" * 80)
    print("\nH(z) = (z^2 + z) / (z^2 - 1.2z + 0.2)")
    print("(Numerator degree = Denominator degree)")
    
    num2 = [1, 1, 0]         # z^2 + z
    den2 = [1, -1.2, 0.2]    # z^2 - 1.2z + 0.2
    
    pfe2 = PartialFractionExpansion(num2, den2)
    print(pfe2.get_info())
    
    # Example 3: Second-order system
    print("\n" + "=" * 80)
    print("EXAMPLE 3: SECOND-ORDER SYSTEM")
    print("=" * 80)
    print("\nH(z) = (z) / (z^2 - 1.5z + 0.5)")
    print("Poles: 1.0 and 0.5")
    
    num3 = [1, 0]            # z
    den3 = [1, -1.5, 0.5]    # z^2 - 1.5z + 0.5
    
    pfe3 = PartialFractionExpansion(num3, den3)
    print(pfe3.get_info())
    
    # Example 4: Third-order system
    print("\n" + "=" * 80)
    print("EXAMPLE 4: THIRD-ORDER SYSTEM")
    print("=" * 80)
    print("\nH(z) = (z^2) / (z^3 - 1.8z^2 + 1.05z - 0.18)")
    print("Three distinct poles")
    
    num4 = [1, 0, 0]                    # z^2
    den4 = [1, -1.8, 1.05, -0.18]      # z^3 - 1.8z^2 + 1.05z - 0.18
    
    pfe4 = PartialFractionExpansion(num4, den4)
    print(pfe4.get_info())
    
    # Example 5: Complex conjugate poles
    print("\n" + "=" * 80)
    print("EXAMPLE 5: COMPLEX CONJUGATE POLES")
    print("=" * 80)
    print("\nH(z) = (z) / (z^2 - 1.4z + 0.65)")
    print("Poles: complex conjugate pair (oscillatory response)")
    
    num5 = [1, 0]             # z
    den5 = [1, -1.4, 0.65]    # z^2 - 1.4z + 0.65
    
    pfe5 = PartialFractionExpansion(num5, den5)
    print(pfe5.get_info())
    
    # Example 6: Repeated poles
    print("\n" + "=" * 80)
    print("EXAMPLE 6: REPEATED POLES")
    print("=" * 80)
    print("\nH(z) = (z) / (z - 0.5)^2")
    print("     = (z) / (z^2 - z + 0.25)")
    print("Double pole at z = 0.5")
    
    num6 = [1, 0]             # z
    den6 = [1, -1, 0.25]      # (z - 0.5)^2 = z^2 - z + 0.25
    
    pfe6 = PartialFractionExpansion(num6, den6)
    print(pfe6.get_info())
    
    # Create comprehensive visualization
    fig = plt.figure(figsize=(18, 14))
    fig.suptitle('Partial Fraction Expansion: Analysis and Verification', 
                 fontsize=16, fontweight='bold')
    
    examples = [
        (pfe1, "Two Distinct Poles", num1, den1, 1),
        (pfe2, "With Direct Term", num2, den2, 2),
        (pfe3, "Second-Order", num3, den3, 3),
        (pfe4, "Third-Order", num4, den4, 4),
        (pfe5, "Complex Conjugate", num5, den5, 5),
        (pfe6, "Repeated Pole", num6, den6, 6)
    ]
    
    for pfe, title, num, den, idx in examples:
        # Pole-zero plot
        ax1 = plt.subplot(4, 6, idx)
        theta = np.linspace(0, 2*np.pi, 100)
        ax1.plot(np.cos(theta), np.sin(theta), 'k--', linewidth=1, alpha=0.5)
        
        # Plot poles (from expansion)
        if len(pfe.poles) > 0:
            ax1.plot(np.real(pfe.poles), np.imag(pfe.poles), 'rx', 
                    markersize=10, markeredgewidth=2)
        
        ax1.axhline(y=0, color='k', linewidth=0.5)
        ax1.axvline(x=0, color='k', linewidth=0.5)
        ax1.grid(True, alpha=0.3)
        ax1.set_title(title, fontsize=9, fontweight='bold')
        ax1.axis('equal')
        ax1.set_xlim([-1.2, 1.2])
        ax1.set_ylim([-1.2, 1.2])
        
        # Impulse response from original system
        ax2 = plt.subplot(4, 6, idx + 6)
        
        # Compute using original transfer function
        num_arr = np.array(num)
        den_arr = np.array(den)
        b_norm = num_arr / den_arr[0]
        a_norm = den_arr / den_arr[0]
        
        # Pad to same length
        max_len = max(len(b_norm), len(a_norm))
        b_padded = np.pad(b_norm, (0, max_len - len(b_norm)))
        a_padded = np.pad(a_norm, (0, max_len - len(a_norm)))
        
        # Compute impulse response
        n_samples = 50
        _, h_original = signal.dimpulse((b_padded, a_padded, 1), n=n_samples)
        h_original = np.squeeze(h_original)
        
        n = np.arange(len(h_original))
        ax2.stem(n, h_original, basefmt=' ', linefmt='b-', markerfmt='bo', 
                label='Original')
        ax2.set_xlabel('n', fontsize=8)
        ax2.set_ylabel('h[n]', fontsize=8)
        ax2.set_title('Impulse Response (Original)', fontsize=9)
        ax2.grid(True, alpha=0.3)
        ax2.tick_params(labelsize=7)
        
        # Impulse response from partial fractions
        ax3 = plt.subplot(4, 6, idx + 12)
        n_pf, h_pf = pfe.synthesize_impulse_response(n_samples)
        ax3.stem(n_pf, h_pf, basefmt=' ', linefmt='r-', markerfmt='ro',
                label='From PFE')
        ax3.set_xlabel('n', fontsize=8)
        ax3.set_ylabel('h[n]', fontsize=8)
        ax3.set_title('Impulse Response (PFE)', fontsize=9)
        ax3.grid(True, alpha=0.3)
        ax3.tick_params(labelsize=7)
        
        # Error between original and PFE
        ax4 = plt.subplot(4, 6, idx + 18)
        error = h_original - h_pf[:len(h_original)]
        ax4.stem(n, error, basefmt=' ', linefmt='g-', markerfmt='go')
        ax4.set_xlabel('n', fontsize=8)
        ax4.set_ylabel('Error', fontsize=8)
        ax4.set_title(f'Error (max: {np.max(np.abs(error)):.2e})', fontsize=9)
        ax4.grid(True, alpha=0.3)
        ax4.tick_params(labelsize=7)
    
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/partial_fractions.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ Partial fraction analysis saved")
    
    # Create detailed comparison plot
    fig2, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig2.suptitle('Detailed Partial Fraction Expansion Analysis', 
                  fontsize=14, fontweight='bold')
    
    # Example 1 detailed analysis
    pfe = pfe1
    num = num1
    den = den1
    
    # Original transfer function
    ax = axes[0, 0]
    ax.text(0.5, 0.8, 'Original H(z):', ha='center', fontsize=12, fontweight='bold',
           transform=ax.transAxes)
    ax.text(0.5, 0.6, f'Num: {num}', ha='center', fontsize=10,
           transform=ax.transAxes)
    ax.text(0.5, 0.5, f'Den: {den}', ha='center', fontsize=10,
           transform=ax.transAxes)
    ax.text(0.5, 0.3, f'Poles: {pfe.poles}', ha='center', fontsize=10,
           transform=ax.transAxes)
    ax.text(0.5, 0.2, f'Residues: {pfe.residues}', ha='center', fontsize=10,
           transform=ax.transAxes)
    ax.axis('off')
    
    # Pole-zero plot
    ax = axes[0, 1]
    theta = np.linspace(0, 2*np.pi, 100)
    ax.plot(np.cos(theta), np.sin(theta), 'k--', linewidth=2, label='Unit Circle')
    ax.plot(np.real(pfe.poles), np.imag(pfe.poles), 'rx', 
           markersize=15, markeredgewidth=3, label='Poles')
    
    for i, pole in enumerate(pfe.poles):
        ax.annotate(f'p{i+1}={pole:.3f}\nr{i+1}={pfe.residues[i]:.3f}',
                   xy=(np.real(pole), np.imag(pole)),
                   xytext=(20, 20), textcoords='offset points',
                   fontsize=9, bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7),
                   arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
    
    ax.axhline(y=0, color='k', linewidth=0.5)
    ax.axvline(x=0, color='k', linewidth=0.5)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('Real', fontsize=12)
    ax.set_ylabel('Imaginary', fontsize=12)
    ax.set_title('Pole-Zero Plot', fontsize=12, fontweight='bold')
    ax.legend()
    ax.axis('equal')
    ax.set_xlim([-1.5, 1.5])
    ax.set_ylim([-1.5, 1.5])
    
    # Frequency response
    ax = axes[0, 2]
    omega = np.linspace(0, np.pi, 512)
    z = np.exp(1j * omega)
    H = np.polyval(num, z) / np.polyval(den, z)
    mag = np.abs(H)
    ax.plot(omega/np.pi, 20*np.log10(mag), 'b-', linewidth=2)
    ax.set_xlabel('Normalized Frequency (×π rad/sample)', fontsize=12)
    ax.set_ylabel('Magnitude (dB)', fontsize=12)
    ax.set_title('Frequency Response', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Impulse response comparison
    ax = axes[1, 0]
    num_arr = np.array(num)
    den_arr = np.array(den)
    b_norm = num_arr / den_arr[0]
    a_norm = den_arr / den_arr[0]
    max_len = max(len(b_norm), len(a_norm))
    b_padded = np.pad(b_norm, (0, max_len - len(b_norm)))
    a_padded = np.pad(a_norm, (0, max_len - len(a_norm)))
    _, h_orig = signal.dimpulse((b_padded, a_padded, 1), n=50)
    h_orig = np.squeeze(h_orig)
    
    n_pf, h_pf = pfe.synthesize_impulse_response(50)
    
    ax.stem(np.arange(len(h_orig)), h_orig, basefmt=' ', linefmt='b-', 
           markerfmt='bo', label='Direct computation')
    ax.stem(n_pf, h_pf, basefmt=' ', linefmt='r--', markerfmt='r^',
           label='From PFE')
    ax.set_xlabel('n', fontsize=12)
    ax.set_ylabel('h[n]', fontsize=12)
    ax.set_title('Impulse Response Comparison', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Individual components
    ax = axes[1, 1]
    n = np.arange(50)
    for i, (r, p) in enumerate(zip(pfe.residues, pfe.poles)):
        component = r * (p ** n)
        ax.plot(n, np.real(component), label=f'Component {i+1}: {r:.3f}·({p:.3f})^n',
               linewidth=2)
    ax.plot(n, h_pf, 'k--', linewidth=2, label='Sum (total h[n])')
    ax.set_xlabel('n', fontsize=12)
    ax.set_ylabel('Amplitude', fontsize=12)
    ax.set_title('Individual PFE Components', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Error analysis
    ax = axes[1, 2]
    error = h_orig - h_pf[:len(h_orig)]
    ax.stem(np.arange(len(error)), error, basefmt=' ', linefmt='g-', markerfmt='go')
    ax.set_xlabel('n', fontsize=12)
    ax.set_ylabel('Error', fontsize=12)
    ax.set_title(f'Reconstruction Error\n(Max: {np.max(np.abs(error)):.2e})', 
                fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/partial_fractions_detailed.png', dpi=300, bbox_inches='tight')
    print(f"✓ Detailed partial fraction analysis saved")
    
    print("\n" + "=" * 80)
    print("KEY CONCEPTS")
    print("=" * 80)
    print("1. Partial Fraction Expansion: Decompose H(z) into simpler terms")
    print("2. Each term corresponds to a pole of the system")
    print("3. Residues determine the amplitude of each exponential")
    print("4. Time domain: h[n] = Σ r[i]·(p[i])^n·u[n]")
    print("5. Useful for: inverse Z-transform, system analysis")
    print("6. Complex conjugate poles → oscillatory components")
    print("7. Repeated poles → polynomial-weighted exponentials")
    print("=" * 80)


if __name__ == "__main__":
    demonstrate_partial_fractions()
    plt.show()
