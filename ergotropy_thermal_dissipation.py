import json
import os
import numpy as np
from collections import defaultdict
from numba import jit
from scipy.linalg import eigh
from scipy.sparse.linalg import expm_multiply
from scipy.sparse import csr_matrix, diags, eye, kron
from joblib import Parallel, delayed

# -------------------------
# Parameter grids
# -------------------------
N_list = [4, 6, 8, 10, 12]
beta_list = np.round(np.linspace(0, 10, 101, endpoint=True), 1)
gamma_list = np.round(np.linspace(0, 0.01, 101, endpoint=True), 4)

# Fixed parameters
J_tfim = 0.5
h_tfim = 1.0
J_dyn = np.pi / 4.0
h_dyn = 0.0
K = -np.pi / 4.0
w0 = 1.0
T = 1.0

output_file = "ergotropy_results_thermal_dissipation.json"

# -------------------------
# Cache for thermal states
# -------------------------
thermal_cache = {}

def get_thermal_rho(N, beta):
    key = (N, beta)
    if key in thermal_cache:
        return thermal_cache[key].copy()
    
    dim = 1 << N
    id2 = eye(2, dtype=complex, format='csr')
    sx = csr_matrix([[0, 1], [1, 0]], dtype=complex)
    sz = csr_matrix([[1, 0], [0, -1]], dtype=complex)

    def sparse_kron(ops):
        out = ops[0]
        for op in ops[1:]:
            out = kron(out, op, format='csr')
        return out

    H_tfim = csr_matrix((dim, dim), dtype=complex)
    for j in range(N):
        ops = [id2] * N
        ops[j] = sx
        ops[(j + 1) % N] = sx
        H_tfim += J_tfim * sparse_kron(ops)
    for j in range(N):
        ops = [id2] * N
        ops[j] = sz
        H_tfim += h_tfim * sparse_kron(ops)

    H_tfim_dense = H_tfim.toarray()
    evals, evecs = eigh(H_tfim_dense)
    shift = np.min(evals)
    w = np.exp(-beta * (evals - shift))
    w /= np.sum(w)
    rho = (evecs * w) @ evecs.conj().T
    thermal_cache[key] = rho.copy()
    return rho

# -------------------------
# Numba helpers
# -------------------------
@jit(nopython=True, fastmath=True)
def sz_string_diag(j, N):
    d = np.ones(1 << N, dtype=np.int8)
    step = 1 << j
    for i in range(step, 1 << N, 2 * step):
        d[i:i+step] = -1
    return d

@jit(nopython=True, fastmath=True)
def parity_diag(N):
    d = np.ones(1 << N, dtype=np.int8)
    for j in range(N):
        step = 1 << j
        for i in range(step, 1 << N, 2 * step):
            d[i:i+step] *= -1
    return d

# -------------------------
# Ergotropy helper
# -------------------------
def compute_ergotropy(rho, X_diag_unsorted, X_sorted_asc):
    rho = 0.5 * (rho + rho.conj().T)
    evals = np.linalg.eigvalsh(rho)
    evals = np.clip(evals, 0, None)
    trace = np.sum(evals)
    if trace > 0:
        evals /= trace
    evals_desc = np.sort(evals)[::-1]
    passive = np.dot(evals_desc, X_sorted_asc)
    actual = np.sum(np.real(np.diag(rho)) * X_diag_unsorted)
    return max(actual - passive, 0.0)

# -------------------------
# Simulation for a single gamma
# -------------------------
def simulate_gamma(gamma, N, beta, rho0, 
                   Hk, H0, Lj_plus, Lj_minus, LjdagLj_plus, LjdagLj_minus,
                   Xop_diag_shifted, X_sorted_asc, n_kicks):
    dim = 1 << N
    nth = 1.0 / (np.exp(beta * w0) - 1.0) if beta != 0 else 0.0
    gamma_down = gamma * (nth + 1)
    gamma_up   = gamma * nth

    I_dim = eye(dim, dtype=complex, format='csr')
    L_coh = -1j * (kron(I_dim, H0) - kron(H0.T, I_dim))
    L_diss = csr_matrix((dim*dim, dim*dim), dtype=complex)
    for Lp, Lm, Ldp, Ldm in zip(Lj_plus, Lj_minus, LjdagLj_plus, LjdagLj_minus):
        L_diss += gamma_up * kron(Lp.conj(), Lp)
        L_diss += gamma_down * kron(Lm.conj(), Lm)
        L_diss -= 0.5 * gamma_up * kron(I_dim, Ldp)
        L_diss -= 0.5 * gamma_up * kron(Ldp.T, I_dim)
        L_diss -= 0.5 * gamma_down * kron(I_dim, Ldm)
        L_diss -= 0.5 * gamma_down * kron(Ldm.T, I_dim)
    L_super = L_coh + L_diss
    L_super_T = L_super * T

    def step_continuous(rho):
        vec = rho.ravel(order='F')
        vec = expm_multiply(L_super_T, vec)
        return vec.reshape((dim, dim), order='F')

    def apply_kick(rho):
        rho = expm_multiply(-1j * T * Hk, rho)
        rho = expm_multiply( 1j * T * Hk, rho.T).T
        return rho

    def expectation_X(rho):
        return float(np.sum(np.real(np.diag(rho)) * Xop_diag_shifted))

    rho = rho0.copy()
    X_vals = [expectation_X(rho)]
    Erg_vals = [compute_ergotropy(rho, Xop_diag_shifted, X_sorted_asc)]

    for _ in range(n_kicks):
        rho = apply_kick(rho)
        rho = step_continuous(rho)
        X_vals.append(expectation_X(rho))
        Erg_vals.append(compute_ergotropy(rho, Xop_diag_shifted, X_sorted_asc))
    print(gamma, end='\r')

    return X_vals, Erg_vals

# -------------------------
# File I/O and missing entries detection
# -------------------------
def load_existing_data():
    """Load data from JSON file, return dict with numeric keys."""
    if not os.path.exists(output_file):
        return {N: {beta: {gamma: {} for gamma in gamma_list} for beta in beta_list} for N in N_list}
    with open(output_file, 'r') as f:
        raw = json.load(f)
    # Convert string keys back to numbers
    data = {}
    for N_str, beta_dict in raw.items():
        N = int(N_str)
        data[N] = {}
        for beta_str, gamma_dict in beta_dict.items():
            beta = float(beta_str)
            data[N][beta] = {}
            for gamma_str, val in gamma_dict.items():
                gamma = float(gamma_str)
                data[N][beta][gamma] = val
    return data

def find_missing_entries(data):
    """Return list of (N, beta, gamma) not present in data."""
    missing = []
    for N in N_list:
        for beta in beta_list:
            for gamma in gamma_list:
                if data[N][beta][gamma] == {}:
                    missing.append((N, beta, gamma))
    return missing

def save_data(data):
    """Write data to JSON file."""
    with open(output_file, 'w') as f:
        json.dump(data, f, indent=4)

# -------------------------
# Main script
# -------------------------
if __name__ == "__main__":
    print(f"Output file: {output_file}")

    # Load existing data
    data = load_existing_data()
    missing = find_missing_entries(data)

    total = len(N_list) * len(beta_list) * len(gamma_list)
    print(f"Found {len(missing)} missing entries out of {total} total.")

    if not missing:
        print("All entries already computed. Exiting.")
        exit()

    # Group missing entries by N and beta for efficient execution
    grouped = defaultdict(lambda: defaultdict(list))
    for (N, beta, gamma) in missing:
        grouped[N][beta].append(gamma)

    # Process only N that have missing entries
    for N in sorted(grouped.keys()):
        print(f"\n=== N={N} ===")
        dim = 1 << N
        n_kicks = N

        # Build N-dependent operators (shared across beta and gamma)
        id2 = eye(2, dtype=complex, format='csr')
        sx = csr_matrix([[0, 1], [1, 0]], dtype=complex)
        sz = csr_matrix([[1, 0], [0, -1]], dtype=complex)
        sp = csr_matrix([[0, 1], [0, 0]], dtype=complex)
        sm = csr_matrix([[0, 0], [1, 0]], dtype=complex)

        Hk_diag = np.zeros(dim, dtype=float)
        Xop_diag = np.zeros(dim, dtype=float)
        for j in range(N):
            diag_j = sz_string_diag(j, N)
            Hk_diag += K * diag_j
            Xop_diag += diag_j
        X_min = np.min(Xop_diag)
        Xop_diag_shifted = Xop_diag - X_min
        X_sorted_asc = np.sort(Xop_diag_shifted)
        Hk = diags(Hk_diag, format='csr', dtype=complex)

        def sparse_kron(ops):
            out = ops[0]
            for op in ops[1:]:
                out = kron(out, op, format='csr')
            return out

        H0 = csr_matrix((dim, dim), dtype=complex)
        for j in range(N):
            ops = [id2] * N
            ops[j] = sx
            ops[(j + 1) % N] = sx
            H0 += J_dyn * sparse_kron(ops)
        for j in range(N):
            ops = [id2] * N
            ops[j] = sz
            H0 += h_dyn * sparse_kron(ops)

        Lj_plus, Lj_minus = [], []
        LjdagLj_plus, LjdagLj_minus = [], []
        for j in range(N):
            ops = [id2] * N
            ops[j] = sp
            Lp = sparse_kron(ops)
            Lm = Lp.T
            Lj_plus.append(Lp)
            Lj_minus.append(Lm)
            LjdagLj_plus.append(Lp.T @ Lp)
            LjdagLj_minus.append(Lm.T @ Lm)

        # Process each beta that has missing gammas
        for beta in sorted(grouped[N].keys()):
            missing_gammas = grouped[N][beta]
            print(f"  beta = {beta:.1f} -> {len(missing_gammas)} missing gamma(s)")
            rho0 = get_thermal_rho(N, beta)

            # Parallel execution over missing gamma values
            results = Parallel(n_jobs=-1 if N<12 else 4, backend='loky')(
                delayed(simulate_gamma)(
                    gamma, N, beta, rho0,
                    Hk, H0, Lj_plus, Lj_minus, LjdagLj_plus, LjdagLj_minus,
                    Xop_diag_shifted, X_sorted_asc, n_kicks
                )
                for gamma in missing_gammas
            )

            # Update data structure and save after each beta
            for gamma, (X_vals, Erg_vals) in zip(missing_gammas, results):
                data[N][beta][gamma] = {"X": X_vals, "Erg": Erg_vals}
            save_data(data)
            print(f"    Saved results for beta={beta:.1f}")

    print("\nAll missing entries have been computed and saved.")