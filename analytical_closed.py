import numpy as np
from scipy.linalg import expm

# ==============================================
# 1. Parameters
# ==============================================
N = 10                     # works for any N (even or odd)
beta_global = 10.0
Jth, hth = 0.5, 1.0       # TFIM couplings
J = np.pi / 4.0
b = -np.pi / 4.0
g = 2.0

# Pauli matrices
sx = np.array([[0, 1], [1, 0]], dtype=complex)
sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
sz = np.array([[1, 0], [0, -1]], dtype=complex)
I2 = np.eye(2, dtype=complex)

def kron_list(op_list):
    M = op_list[0]
    for op in op_list[1:]:
        M = np.kron(M, op)
    return M

# ==============================================
# 2. Exact diagonalisation setup (spin basis)
# ==============================================
Sx, Sy, Sz = [], [], []
for i in range(N):
    ops = [I2] * N
    ops[i] = sx; Sx.append(kron_list(ops))
    ops[i] = sy; Sy.append(kron_list(ops))
    ops[i] = sz; Sz.append(kron_list(ops))

H_th = np.zeros((2**N, 2**N), dtype=complex)
for i in range(N):
    j = (i + 1) % N
    H_th += Jth * Sx[i] @ Sx[j]
    H_th += hth * Sz[i]

H0_spin = (g / 2) * sum(Sz)

H_K = b * sum(Sz)
H_I = J * sum(Sx[i] @ Sx[(i+1) % N] for i in range(N))
U_F = expm(-1j * H_K) @ expm(-1j * H_I)

rho0 = expm(-beta_global * H_th)
Z_spin = np.trace(rho0).real
rho0 /= Z_spin

def energy_ED(m):
    if m == 0:
        return np.trace(rho0 @ H0_spin).real
    U_m = np.linalg.matrix_power(U_F, m)
    rho_m = U_m @ rho0 @ U_m.conj().T
    return np.trace(rho_m @ H0_spin).real

# ==============================================
# 3. Momentum‑space analytics
# ==============================================
def generate_k_ap(N):
    """Return list of independent k in (0,π] for antiperiodic (even) sector."""
    k_list = []
    for n in range(N):
        k = (2*n + 1) * np.pi / N
        if 0 < k <= np.pi:
            k_list.append(k)
    return sorted(set(k_list))   # set to remove possible duplicates

def generate_k_p(N):
    """Return list of independent k in [0,π] for periodic (odd) sector."""
    k_list = []
    for n in range(N):
        k = 2 * n * np.pi / N
        if 0 <= k <= np.pi:
            k_list.append(k)
    return sorted(set(k_list))

k_ap = generate_k_ap(N)
k_p  = generate_k_p(N)

print(f"Even sector k (antiperiodic): {k_ap}")
print(f"Odd sector k (periodic)   : {k_p}")

def mode_partition(k):
    eps = 2 * (Jth * np.cos(k) - hth)
    Delta = 2 * Jth * np.sin(k)
    if np.isclose(k, 0.0) or np.isclose(k, np.pi):
        Zk  = 1 + np.exp(-beta_global * eps)
        ZkP = 1 - np.exp(-beta_global * eps)
        E = None
    else:
        E = np.sqrt(eps**2 + Delta**2)
        Z_even = 2 * np.exp(-beta_global * eps) * np.cosh(beta_global * E)
        Z_odd  = 2 * np.exp(-beta_global * eps)
        Zk  = Z_even + Z_odd
        ZkP = Z_even - Z_odd
    return Zk, ZkP, eps, Delta, E

# Parity weights
Z_ap, Z_apP = 1.0, 1.0
for k in k_ap:
    Zk, ZkP, _, _, _ = mode_partition(k)
    Z_ap  *= Zk
    Z_apP *= ZkP

Z_p, Z_pP = 1.0, 1.0
for k in k_p:
    Zk, ZkP, _, _, _ = mode_partition(k)
    Z_p  *= Zk
    Z_pP *= ZkP

Z_plus  = 0.5 * (Z_ap + Z_apP)
Z_minus = 0.5 * (Z_p - Z_pP)
Z = Z_plus + Z_minus
w_plus  = Z_plus / Z
w_minus = Z_minus / Z
print(f"Parity weights: w+ = {w_plus:.12f}, w- = {w_minus:.12f}")

# Precompute products of Z^P excluding each mode (for ZkP=0 handling)
Z_pP_except = {}
for k in k_p:
    _, ZkP, _, _, _ = mode_partition(k)
    if not np.isclose(ZkP, 0):
        Z_pP_except[k] = Z_pP / ZkP
    else:
        prod = 1.0
        for q in k_p:
            if q != k:
                _, ZqP, _, _, _ = mode_partition(q)
                prod *= ZqP
        Z_pP_except[k] = prod

def alpha_beta_km(k, m):
    if m == 0:
        return 1.0+0.0j, 0.0+0.0j
    xi = np.cos(2*b) * np.cos(2*J) + np.sin(2*b) * np.sin(2*J) * np.cos(k)
    xi = np.clip(xi, -1.0, 1.0)
    theta = np.arccos(xi)
    U_m1 = np.sin(m * theta) / np.sin(theta)
    U_m2 = np.sin((m-1) * theta) / np.sin(theta) if m > 1 else 0.0
    alpha1 = np.exp(2j*b) * (np.cos(2*J) - 1j * np.sin(2*J) * np.cos(k))
    beta1  = 1j * np.exp(-2j*b) * np.sin(2*J) * np.sin(k)
    alpha_m = alpha1 * U_m1 - U_m2
    beta_m  = beta1 * U_m1
    return alpha_m, beta_m

def A_B_contributions(k, m):
    eps = 2 * (Jth * np.cos(k) - hth)
    Delta = 2 * Jth * np.sin(k)
    if np.isclose(k, 0.0) or np.isclose(k, np.pi):
        Zk  = 1 + np.exp(-beta_global * eps)
        ZkP = 1 - np.exp(-beta_global * eps)
        A = (1 - np.exp(-beta_global * eps)) / Zk
        if np.isclose(ZkP, 0):
            B = None
        else:
            B = Zk / ZkP
        return A, B
    else:
        E = np.sqrt(eps**2 + Delta**2)
        alpha_m, beta_m = alpha_beta_km(k, m)
        tanh_bE = np.tanh(beta_global * E)
        if E > 1e-14:
            val_z = (eps / E) * (np.abs(alpha_m)**2 - np.abs(beta_m)**2) + (2 * Delta / E) * np.real(alpha_m * beta_m)
        else:
            val_z = 0.0
        even_expect = 2 * tanh_bE * val_z
        cosh_bE = np.cosh(beta_global * E)
        ratio_A = cosh_bE / (cosh_bE + 1)
        A = ratio_A * even_expect
        if np.isclose(cosh_bE, 1.0):
            B = 0.0
        else:
            ratio_B = cosh_bE / (cosh_bE - 1)
            B = ratio_B * even_expect
        return A, B

def energy_analytic(m):
    # Even sector (antiperiodic)
    sum_plus = 0.0
    for k in k_ap:
        A, B = A_B_contributions(k, m)
        sum_plus += (A * Z_ap + B * Z_apP) / (2 * Z_plus)

    # Odd sector (periodic)
    sum_minus = 0.0
    for k in k_p:
        A, B = A_B_contributions(k, m)
        if B is None:   # ZkP == 0
            Zk = mode_partition(k)[0]
            contrib = - Zk * Z_pP_except[k]
            sum_minus += contrib / (2 * Z_minus)
        else:
            sum_minus += (A * Z_p - B * Z_pP) / (2 * Z_minus)

    return (g / 2) * (w_plus * sum_plus + w_minus * sum_minus)

# ==============================================
# 4. Comparison
# ==============================================
print("\n m    ED <H0>          Analytic <H0>      Diff")
for m in range(N+1):
    ed_val = energy_ED(m)
    an_val = energy_analytic(m)
    print(f"{m:2d}  {ed_val:16.12f}  {an_val:16.12f}  {abs(ed_val-an_val):.2e}")