import json
import numpy as np
import matplotlib.pyplot as plt
from joblib import Parallel, delayed

from scipy.linalg import expm, eigh
from scipy.integrate import solve_ivp

# -------------------------
# User parameters
# -------------------------
N = 100
# TFIM (thermal initialization)
J_tfim = 0.5
h_tfim = 1.0

# dynamics
J_dyn = np.pi / 4.0
h_dyn = 0.0
gamma = 0.000  # dissipation (0 for unitary)
K = -np.pi / 4.0
T = 1.0
tfinal = N
n_steps = int(tfinal / T)

beta = 10.0
rtol = 1e-10
atol = 1e-12

betas = np.round(np.linspace(0, 10, 101, endpoint=True), 1)
gammas = np.round(np.linspace(0, 0.01, 101, endpoint=True), 4)

results = {str(b).ljust(4, '0'): {str(g).ljust(10, '0'): None for g in gammas} for b in betas}

def res(beta, gamma):
    # -------------------------
    # small numeric utilities
    # -------------------------
    def logsumexp(a):
        a = np.asarray(a, dtype=float)
        if a.size == 0:
            return -np.inf
        m = np.max(a)
        if not np.isfinite(m):
            return m
        s = np.sum(np.exp(a - m))
        return m + np.log(s)

    # -------------------------
    # Pauli matrices and utilities
    # -------------------------
    id2 = np.eye(2, dtype=complex)
    sx = np.array([[0,1],[1,0]], dtype=complex)
    sy = np.array([[0,-1j],[1j,0]], dtype=complex)
    sz = np.array([[1,0],[0,-1]], dtype=complex)

    def kronN(ops):
        out = ops[0]
        for op in ops[1:]:
            out = np.kron(out, op)
        return out

    def is_self_mode(k):
        return np.isclose(k % (2*np.pi), 0.0) or np.isclose(k % (2*np.pi), np.pi)

    # -------------------------
    # analytic local block diagonalization
    # -------------------------
    def analytic_eigh_Hk(J, h, k, is_self):
        a = 2.0 * (h - J * np.cos(k))
        b = 2.0 * J * np.sin(k)
        if is_self:
            evals = np.array([-a/2, +a/2], dtype=float)
            evecs = np.array([[0,1],[1,0]], dtype=float)
            return evals, evecs
        lam = np.sqrt(a*a + b*b)
        evals = np.array([-lam, 0.0, 0.0, +lam], dtype=float)
        v_minus = np.array([b, 0, 0, lam + a], dtype=float)
        v_plus  = np.array([b, 0, 0, -(lam - a)], dtype=float)
        nm = np.linalg.norm([b, lam + a]) if np.linalg.norm([b, lam + a]) != 0 else 1.0
        npv = np.linalg.norm([b, -(lam - a)]) if np.linalg.norm([b, -(lam - a)]) != 0 else 1.0
        v_minus = v_minus / nm
        v_plus = v_plus / npv
        v0_1 = np.array([0,0,1,0], dtype=float)
        v0_2 = np.array([0,1,0,0], dtype=float)
        evecs = np.column_stack([v_minus, v0_1, v0_2, v_plus])
        return evals, evecs

    # -------------------------
    # pick representative k-lists for APBC/PBC
    # -------------------------
    def reps_from_bc(N, apbc):
        if apbc:
            klist = [(2*n+1) * np.pi / N for n in range(N)]
        else:
            klist = [(2*n) * np.pi / N for n in range(N)]
        reps = sorted(list(dict.fromkeys([round(float(k % (2*np.pi)),12) for k in klist if 0 <= (k % (2*np.pi)) <= np.pi])))
        return reps

    reps_apbc = reps_from_bc(N, True)
    reps_pbc  = reps_from_bc(N, False)

    # -------------------------
    # Compute per-block eigen-data and build block-level sums
    # -------------------------
    def block_level_data(reps, J_block, h_block, beta):
        """
        For each block (k in reps) return:
          - lists of per-eigenstate energies (evals)
          - per-eigenstate parity eigenvalues (+1/-1)
          - per-eigenstate observable values: n, m_real, m_imag
          - per-eigenstate weights in log domain logw = -beta * evals
        """
        M = len(reps)
        blocks = []
        for k in reps:
            is_s = is_self_mode(k)
            evals, evecs = analytic_eigh_Hk(J_block, h_block, k, is_s)
            logw = -beta * np.array(evals, dtype=float)

            if is_s:
                # 2-state block
                n_op = np.array([[0,0],[0,1]], dtype=complex)
                diag_n = np.real(np.sum(np.conj(evecs) * (n_op @ evecs), axis=0))
                # parity on eigenstates
                P_self = np.array([[1, 0], [0, -1]], dtype=complex)
                parvals = np.real(np.sum(np.conj(evecs) * (P_self @ evecs), axis=0))
                m_vals = np.array([0.0, 0.0], dtype=complex)
                blocks.append({
                    'is_self': True,
                    'evals': evals,
                    'logw': logw,
                    'parvals': parvals,
                    'n_vals': diag_n,
                    'm_vals': m_vals
                })
            else:
                # 4-state block
                c_k = np.zeros((4,4), dtype=complex); c_m = np.zeros((4,4), dtype=complex)
                for nk in [0,1]:
                    for nm in [0,1]:
                        idx = nk + 2*nm
                        if nk == 1: c_k[0+2*nm, idx] = 1.0
                        if nm == 1: c_m[nk+0, idx] = (-1)**(nk)
                cd_k = c_k.conj().T; cd_m = c_m.conj().T
                n_k_mat = cd_k @ c_k
                m_pair_op = cd_k @ cd_m

                diag_n = np.real(np.sum(np.conj(evecs) * (n_k_mat @ evecs), axis=0))
                diag_m_pair = np.sum(np.conj(evecs) * (m_pair_op @ evecs), axis=0)

                P_pair = np.diag([1, -1, -1, 1]).astype(complex)
                parvals = np.real(np.sum(np.conj(evecs) * (P_pair @ evecs), axis=0))

                blocks.append({
                    'is_self': False,
                    'evals': evals,
                    'logw': logw,
                    'parvals': parvals,
                    'n_vals': diag_n,
                    'm_vals': diag_m_pair
                })
        return blocks

    # -------------------------
    # DP over parity to compute Z_even/Z_odd and fixed-parity per-block expectations
    # (numerically stabilized by per-block scaling)
    # -------------------------
    def parity_dp_partition_and_expectations(reps, J_block, h_block, beta):
        """
        Given reps (list of k), compute:
        - Z_even_total, Z_odd_total (partition func for global parity even/odd)
        - per-block expectations conditioned on global parity even and on odd:
            returns arrays (n_even[i], m_re_even[i], m_im_even[i]) and similarly for odd.
        Method: for each block, collect per-eigenstate weights w_j = exp(logw_j).
        We scale each block by sigma_i = max_j w_j to stabilize computations.
        Then perform prefix/suffix DP using the scaled block sums.
        """
        blocks = block_level_data(reps, J_block, h_block, beta)
        M = len(blocks)

        # per-block scaled sums
        A_tilde = np.zeros(M)   # sum of weights for parity +1 (scaled)
        B_tilde = np.zeros(M)   # sum of weights for parity -1 (scaled)
        Opos_n = np.zeros(M)    # scaled sum w_j * n_j for parity +1
        Oneg_n = np.zeros(M)
        Opos_mr = np.zeros(M); Oneg_mr = np.zeros(M)
        Opos_mi = np.zeros(M); Oneg_mi = np.zeros(M)
        sigma_log = np.zeros(M) # log of scale factor per block

        for i, blk in enumerate(blocks):
            logw = np.array(blk['logw'], dtype=float)
            # scale factor: s = max_j exp(logw_j) = exp(max_logw)
            max_logw = np.max(logw)
            sigma_log[i] = max_logw
            wtilde = np.exp(logw - max_logw)   # now max entry ~1, avoids underflow
            parvals = np.array(blk['parvals'], dtype=float)
            n_vals = np.array(blk['n_vals'], dtype=float)
            m_vals = np.array(blk['m_vals'], dtype=complex)

            pos_mask = parvals > 0
            neg_mask = parvals < 0

            A_tilde[i] = np.sum(wtilde[pos_mask]) if np.any(pos_mask) else 0.0
            B_tilde[i] = np.sum(wtilde[neg_mask]) if np.any(neg_mask) else 0.0

            Opos_n[i] = np.sum(wtilde[pos_mask] * n_vals[pos_mask]) if np.any(pos_mask) else 0.0
            Oneg_n[i] = np.sum(wtilde[neg_mask] * n_vals[neg_mask]) if np.any(neg_mask) else 0.0

            Opos_mr[i] = np.sum(wtilde[pos_mask] * np.real(m_vals[pos_mask])) if np.any(pos_mask) else 0.0
            Oneg_mr[i] = np.sum(wtilde[neg_mask] * np.real(m_vals[neg_mask])) if np.any(neg_mask) else 0.0

            Opos_mi[i] = np.sum(wtilde[pos_mask] * np.imag(m_vals[pos_mask])) if np.any(pos_mask) else 0.0
            Oneg_mi[i] = np.sum(wtilde[neg_mask] * np.imag(m_vals[neg_mask])) if np.any(neg_mask) else 0.0

        # Prefix DP with scaled sums (linear domain)
        prefix_even = np.zeros(M+1)
        prefix_odd = np.zeros(M+1)
        prefix_even[0] = 1.0
        prefix_odd[0] = 0.0
        for i in range(M):
            prefix_even[i+1] = prefix_even[i] * A_tilde[i] + prefix_odd[i] * B_tilde[i]
            prefix_odd[i+1]  = prefix_even[i] * B_tilde[i] + prefix_odd[i] * A_tilde[i]

        # Suffix DP (from the right)
        suffix_even = np.zeros(M+1)
        suffix_odd = np.zeros(M+1)
        suffix_even[M] = 1.0
        suffix_odd[M]  = 0.0
        for i in range(M-1, -1, -1):
            suffix_even[i] = A_tilde[i] * suffix_even[i+1] + B_tilde[i] * suffix_odd[i+1]
            suffix_odd[i]  = B_tilde[i] * suffix_even[i+1] + A_tilde[i] * suffix_odd[i+1]

        # Z_even_scaled and Z_odd_scaled are partition functions with scaled blocks:
        Z_even_scaled = prefix_even[M]
        Z_odd_scaled  = prefix_odd[M]

        # Actual log partition functions: add back sum sigma_log over blocks
        total_sigma_log = np.sum(sigma_log)
        # Z_even = exp(total_sigma_log) * Z_even_scaled, similarly Z_odd
        # But for weights ratio only scaled values suffice; for diagnostics we compute logs:
        if Z_even_scaled > 0:
            logZ_even = total_sigma_log + np.log(Z_even_scaled)
        else:
            logZ_even = -np.inf
        if Z_odd_scaled > 0:
            logZ_odd = total_sigma_log + np.log(Z_odd_scaled)
        else:
            logZ_odd = -np.inf

        # Now compute per-block expectations conditioned on global parity even/odd
        n_even = np.zeros(M); m_re_even = np.zeros(M); m_im_even = np.zeros(M)
        n_odd  = np.zeros(M); m_re_odd  = np.zeros(M); m_im_odd  = np.zeros(M)

        for i in range(M):
            # Partition function of rest blocks (excluding block i), scaled:
            # rest_even_scaled = prefix_even[i] * suffix_even[i+1] + prefix_odd[i] * suffix_odd[i+1]
            rest_even_scaled = prefix_even[i] * suffix_even[i+1] + prefix_odd[i] * suffix_odd[i+1]
            rest_odd_scaled  = prefix_even[i] * suffix_odd[i+1]  + prefix_odd[i] * suffix_even[i+1]

            # numerator for global even:
            num_n_even = Opos_n[i] * rest_even_scaled + Oneg_n[i] * rest_odd_scaled
            num_mr_even = Opos_mr[i] * rest_even_scaled + Oneg_mr[i] * rest_odd_scaled
            num_mi_even = Opos_mi[i] * rest_even_scaled + Oneg_mi[i] * rest_odd_scaled

            # numerator for global odd:
            num_n_odd = Opos_n[i] * rest_odd_scaled + Oneg_n[i] * rest_even_scaled
            num_mr_odd = Opos_mr[i] * rest_odd_scaled + Oneg_mr[i] * rest_even_scaled
            num_mi_odd = Opos_mi[i] * rest_odd_scaled + Oneg_mi[i] * rest_even_scaled

            # divide by Z_even_scaled / Z_odd_scaled to get conditional expectation
            if Z_even_scaled > 0:
                n_even[i] = num_n_even / Z_even_scaled
                m_re_even[i] = num_mr_even / Z_even_scaled
                m_im_even[i] = num_mi_even / Z_even_scaled
            else:
                n_even[i] = 0.0; m_re_even[i] = 0.0; m_im_even[i] = 0.0

            if Z_odd_scaled > 0:
                n_odd[i] = num_n_odd / Z_odd_scaled
                m_re_odd[i] = num_mr_odd / Z_odd_scaled
                m_im_odd[i] = num_mi_odd / Z_odd_scaled
            else:
                n_odd[i] = 0.0; m_re_odd[i] = 0.0; m_im_odd[i] = 0.0

        # Return logs and scaled partition functions and expectations
        return {
            'logZ_even': logZ_even,
            'logZ_odd' : logZ_odd,
            'Z_even_scaled': Z_even_scaled,
            'Z_odd_scaled' : Z_odd_scaled,
            'total_sigma_log': total_sigma_log,
            'n_even': n_even, 'm_re_even': m_re_even, 'm_im_even': m_im_even,
            'n_odd':  n_odd,  'm_re_odd':  m_re_odd,  'm_im_odd':  m_im_odd
        }

    # -------------------------
    # ODE RHS + kick builder (kept from your original code)
    # -------------------------
    def make_rhs_and_kick_for_reps(reps):
        kvals = np.array(reps)
        M = len(kvals)
        eps_k = 2.0 * (h_dyn - J_dyn * np.cos(kvals))
        Delta_k = 2.0 * J_dyn * np.sin(kvals)
        is_self = [is_self_mode(k) for k in kvals]

        if len(is_self) == 0:
          def rhs(t, x):
              dx = np.zeros_like(x)
              S = sum(x[3*i] for i in range(M))          # total occupancy (all modes)
              for i in range(M):
                  n = x[3*i]; Re_m = x[3*i+1]; Im_m = x[3*i+2]
                  e = eps_k[i]; d = Delta_k[i]
                  dn_ham = 2.0 * d * Im_m
                  dRe_ham = -2.0 * e * Im_m
                  dIm_ham = 2.0 * e * Re_m + d * (1.0 - 2.0 * n)
                  dn_diss = -4.0 * gamma * (n - S / M)
                  dRe_diss = -4.0 * gamma * Re_m
                  dIm_diss = -4.0 * gamma * Im_m
                  dx[3*i:3*i+3] = [dn_ham + dn_diss,
                                    dRe_ham + dRe_diss,
                                    dIm_ham + dIm_diss]
              return dx
        else:
            def rhs(t, x):
              dx = np.zeros_like(x)
              S = sum(x[3*i] for i in range(M) if not is_self[i]) + 0.5 * sum(x[3*i] for i in range(M) if is_self[i])
              for i in range(M):
                  n = x[3*i]; Re_m = x[3*i+1]; Im_m = x[3*i+2]
                  e = eps_k[i]; d = Delta_k[i]
                  if not is_self[i]:
                      dn_ham = 2.0 * d * Im_m
                      dRe_ham = -2.0 * e * Im_m
                      dIm_ham = 2.0 * e * Re_m + d * (1.0 - 2.0 * n)
                  else:
                      dn_ham = 0; dRe_ham = 0; dIm_ham = 0
                  dn_diss = -4.0 * gamma * (n - 2 * S / N)
                  dRe_diss = -4.0 * gamma * Re_m
                  dIm_diss = -4.0 * gamma * Im_m
                  dx[3*i:3*i+3] = [dn_ham + dn_diss,
                                    dRe_ham + dRe_diss,
                                    dIm_ham + dIm_diss]
              return dx

        def kick(x):
            y = x.copy()
            c, s = np.cos(4.0 * K), np.sin(4.0 * K)
            for i in range(M):
                Re = x[3*i+1]; Im = x[3*i+2]
                y[3*i+1] = c*Re - s*Im
                y[3*i+2] = s*Re + c*Im
            return y
        return rhs, kick

    # -------------------------
    # reconstruct X from mode vector
    # -------------------------
    def compute_X_from_x(reps, x):
        wvec = np.array([1.0 if is_self_mode(k) else 2.0 for k in reps])
        M = len(reps)
        nsum = np.sum(wvec * np.array([x[3*i] for i in range(M)]))
        return float(np.real_if_close(N - 2.0 * nsum))

    # -------------------------
    # integrate each sector
    # -------------------------
    def integrate_sector(reps, x0):
        rhs, kick = make_rhs_and_kick_for_reps(reps)
        x = x0.copy()
        Xtraj = np.zeros(n_steps+1)
        Xtraj[0] = compute_X_from_x(reps, x)
        for n in range(1, n_steps+1):
            sol = solve_ivp(rhs, (0.0, T), x, rtol=rtol, atol=atol)
            x = sol.y[:, -1]
            x = kick(x)
            Xtraj[n] = compute_X_from_x(reps, x)
        return Xtraj

    # -------------------------
    # Build fixed-parity initial conditions and parity weights using DP
    # - For "even" sector we use reps_apbc decomposition (as in the JW mapping)
    # - For "odd"  sector we use reps_pbc decomposition
    # This matches the full-space spin parity partitioning.
    # -------------------------
    # print("N =", N)
    # print("Reps APBC (even sector) :", np.round(reps_apbc,6))
    # print("Reps PBC  (odd  sector) :", np.round(reps_pbc,6))

    dp_ap = parity_dp_partition_and_expectations(reps_apbc, J_tfim, h_tfim, beta)
    dp_pb = parity_dp_partition_and_expectations(reps_pbc,  J_tfim, h_tfim, beta)

    # Use dp_ap's Z_even (log) and dp_pb's Z_odd (log) to get parity weights for spin sectors
    logZ_even = dp_ap['logZ_even']
    logZ_odd  = dp_pb['logZ_odd']
    logZ_total = logsumexp([logZ_even, logZ_odd])
    w_even = float(np.exp(logZ_even - logZ_total)) if np.isfinite(logZ_total) else 0.5
    w_odd  = float(np.exp(logZ_odd  - logZ_total)) if np.isfinite(logZ_total) else 0.5

    # print("\nParity logZ (from DP): even(apbc) logZ_even =", logZ_even, " odd(pbc) logZ_odd =", logZ_odd)
    # print("Parity weights (even,odd) from DP:", w_even, w_odd)

    # Build x0 for modewise integration: use dp_ap expectations for even/APBC, dp_pb expectations for odd/PBC
    def x0_from_dp_for_target(reps, dp_result, target_parity):
        M = len(reps)
        x0 = np.zeros(3*M)
        if target_parity == +1:
            n_arr = dp_result['n_even']; mr_arr = dp_result['m_re_even']; mi_arr = dp_result['m_im_even']
        else:
            n_arr = dp_result['n_odd']; mr_arr = dp_result['m_re_odd']; mi_arr = dp_result['m_im_odd']
        for i in range(M):
            x0[3*i] = float(n_arr[i])
            x0[3*i+1] = float(mr_arr[i])
            x0[3*i+2] = float(mi_arr[i])
        return x0

    x0_even = x0_from_dp_for_target(reps_apbc, dp_ap, +1)
    x0_odd  = x0_from_dp_for_target(reps_pbc,  dp_pb,  -1)

    # print("\ninitial n per-rep (even/APBC):", np.round([x0_even[3*i] for i in range(len(reps_apbc))],6))
    # print("initial n per-rep (odd/PBC) :", np.round([x0_odd[3*i] for i in range(len(reps_pbc))],6))

    init_X_even_mode = compute_X_from_x(reps_apbc, x0_even)
    init_X_odd_mode  = compute_X_from_x(reps_pbc,  x0_odd)
    # print("\nInitial X from modewise:")
    # print("Even/APBC:", init_X_even_mode)
    # print("Odd/PBC :", init_X_odd_mode)

    # -------------------------
    # integrate sectors (modewise)
    # -------------------------
    # print("\nIntegrating sectors (modewise)...")
    X_even = integrate_sector(reps_apbc, x0_even)
    X_odd  = integrate_sector(reps_pbc,  x0_odd)

    # print("Modewise sector X (even/APBC):", np.round(X_even,6))
    # print("Modewise sector X (odd/PBC) :", np.round(X_odd,6))

    # -------------------------
    # parity-weighted average of modewise trajectories
    # -------------------------
    X_mode_parity_avg = w_even * X_even + w_odd * X_odd
    # print("\nModewise parity-weighted average:", np.round(X_mode_parity_avg,6))
    # print("Parity weights used (even,odd):", w_even, w_odd)

    # -------------------------
    # Full-space reference (only for small N)
    # -------------------------
    def compute_full_space_reference(N, J_tfim, h_tfim, J_dyn, K, gamma):
        dim = 2**N
        if dim > 4:
            # print("\nFull-space reference skipped (dimension = 2^N too large).")
            return None
        H_tfim = np.zeros((dim,dim), dtype=complex)
        for i in range(N):
            ops = [id2]*N; ops[i]=sx; ops[(i+1)%N]=sx
            H_tfim += J_tfim * kronN(ops)
        for i in range(N):
            ops = [id2]*N; ops[i]=sz
            H_tfim += h_tfim * kronN(ops)

        evals_full, evecs_full = eigh(H_tfim)
        P_full = 1
        for _ in range(N):
            P_full = np.kron(P_full, sz)
        parities = np.real_if_close(np.sum(np.conj(evecs_full) * (P_full @ evecs_full), axis=0))
        idx_even = np.where(np.isclose(parities, +1.0))[0]
        idx_odd  = np.where(np.isclose(parities, -1.0))[0]

        def logZ_from_indices(indices):
            if len(indices) == 0:
                return -np.inf
            vals = evals_full[indices]
            logw = -beta * vals
            return float(logsumexp(logw))

        logZ_even_full = logZ_from_indices(idx_even)
        logZ_odd_full  = logZ_from_indices(idx_odd)
        logZ_total_full = logsumexp([logZ_even_full, logZ_odd_full])
        w_even_full = float(np.exp(logZ_even_full - logZ_total_full)) if np.isfinite(logZ_total_full) else 0.5
        w_odd_full  = float(np.exp(logZ_odd_full  - logZ_total_full)) if np.isfinite(logZ_total_full) else 0.5

        # build parity-projected Gibbs states and evolve them to compare X(t)
        def build_rho_sector(indices):
            if len(indices) == 0:
                return 0.0, np.zeros((dim,dim), dtype=complex)
            evs = evals_full[indices]
            vecs = evecs_full[:, indices]
            logw = -beta * evs
            logZ = logsumexp(logw)
            p = np.exp(logw - logZ)
            rho = (vecs * p) @ vecs.conj().T
            Z = float(np.exp(logZ))
            return Z, rho

        Z_e_ref, rho_e_ref = build_rho_sector(idx_even)
        Z_o_ref, rho_o_ref = build_rho_sector(idx_odd)

        H0_full = np.zeros((dim,dim), dtype=complex)
        Hk_full = np.zeros((dim,dim), dtype=complex)
        Xop = np.zeros((dim,dim), dtype=complex)
        for j in range(N):
            ops = [id2]*N; ops[j] = sx; ops[(j+1)%N] = sx
            H0_full += J_dyn * kronN(ops)
            ops = [id2]*N; ops[j] = sz
            Hk_full += K * kronN(ops)
            Xop += kronN(ops)

        U_cont_full = expm(-1j * T * H0_full)
        U_kick_full = expm(-1j * T * Hk_full)
        U_once_full = U_kick_full @ U_cont_full

        def evolve_full_sector_rho(rho0):
            rho = rho0.copy()
            Xs = np.zeros(n_steps+1)
            Xs[0] = float(np.real_if_close(np.trace(rho @ Xop)))
            if gamma == 0.0:
                for n in range(1, n_steps+1):
                    rho = U_once_full @ rho @ U_once_full.conj().T
                    Xs[n] = float(np.real_if_close(np.trace(rho @ Xop)))
            else:
                I_dim = np.eye(dim, dtype=complex)
                L_coh = -1j * (np.kron(I_dim, H0_full) - np.kron(H0_full.T, I_dim))
                L_diss = np.zeros((dim*dim, dim*dim), dtype=complex)
                for j in range(N):
                    ops = [id2]*N; ops[j] = sz
                    Lj = kronN(ops)
                    L_diss += gamma * (np.kron(Lj.T, Lj) - np.eye(dim*dim, dtype=complex))
                L_super = L_coh + L_diss
                E_cont = expm(L_super * T)
                U_k = expm(-1j * T * Hk_full)
                U_super = np.kron(U_k.conj(), U_k)
                vec = rho.reshape(dim*dim, order='F').copy()
                for n in range(1, n_steps+1):
                    vec = E_cont @ vec
                    vec = U_super @ vec
                    rho_mat = vec.reshape((dim,dim), order='F')
                    Xs[n] = float(np.real_if_close(np.trace(rho_mat @ Xop)))
            return Xs

        X_full_even = evolve_full_sector_rho(rho_e_ref) if Z_e_ref>0 else np.zeros(n_steps+1)
        X_full_odd  = evolve_full_sector_rho(rho_o_ref) if Z_o_ref>0 else np.zeros(n_steps+1)
        X_full_parity_mixed = w_even_full * X_full_even + w_odd_full * X_full_odd

        return {
            'X_full_even': X_full_even,
            'X_full_odd': X_full_odd,
            'X_full_parity_mixed': X_full_parity_mixed,
            'weights_full': (w_even_full, w_odd_full),
            'logZ_even_full': logZ_even_full,
            'logZ_odd_full': logZ_odd_full
        }

    full_ref = compute_full_space_reference(N, J_tfim, h_tfim, J_dyn, K, gamma)
    # if full_ref is not None:
    #     print("\nFull-space results (reference):")
    #     print("Full-space weights (even,odd):", full_ref['weights_full'])
    #     print("DP weights (even,odd)        :", (w_even, w_odd))
    #     print("\nComparison of trajectories (mode vs full):")
    #     print("Max abs diff (mode avg vs full):", np.max(np.abs(X_mode_parity_avg - full_ref['X_full_parity_mixed'])))
    #     print("Initial X comparison:")
    #     print("  Modewise even init:", init_X_even_mode, "Full-space even init:", full_ref['X_full_even'][0])
    #     print("  Modewise odd init:", init_X_odd_mode, "Full-space odd init:", full_ref['X_full_odd'][0])
    # else:
    #     print("\nFull-space reference not computed (N too large or skipped).")

    # plt.plot(X_mode_parity_avg)
    # plt.show()

    return X_mode_parity_avg

# for beta in betas:
#     for gamma in gammas:
#         X = res(beta, gamma)
#         b, g = str(beta).ljust(4, '0'), str(gamma).ljust(6, '0')
#         results[b][g] = X
#         print(b, g, end='\r')

def process_pair(beta, gamma):
    X = res(beta, gamma)
    print(str(beta).ljust(4, '0'), str(gamma).ljust(10, '0'), end='\r')
    return (str(beta).ljust(4, '0'), str(gamma).ljust(10, '0'), X)

# Use Parallel to run all pairs in parallel
results_list = Parallel(n_jobs=-1)(
    delayed(process_pair)(beta, gamma) for beta in betas for gamma in gammas
)

# Reassemble into the nested dictionary
results = {}
for b, g, X in results_list:
    if b not in results:
        results[b] = {}
    if isinstance(X, np.ndarray):
        X = X.tolist()
    results[b][g] = X

with open(f"decoherence_data.json", 'w') as f:
    json.dump(results, f, indent=4)