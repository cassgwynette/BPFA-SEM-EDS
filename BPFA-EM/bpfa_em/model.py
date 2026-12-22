"""Online (stochastic / mini-batch) BPFA-EM dictionary learning.

This implements the BPFA-EM algorithm of Sertoglu & Paisley,
"Scalable Bayesian nonparametric dictionary learning" (EUSIPCO 2015),
in the online mini-batch formulation laid out in Wells' PhD thesis
*Computational Methods for Real-Time Subsampled STEM* (Univ. of
Liverpool, 2024), Chapter 3 (§3.1-§3.2, Algorithm 6).  That is the
stochastic EM extension sketched in Sertoglu §3.2: each iteration
sparse-codes one mini-batch ``C_t`` and takes a Robbins-Monro
weighted step (rate ``rho_t``) toward the batch-restricted optimum
for the dictionary ``W`` (Sertoglu Eq. 19) and for ``q(pi_k)``
(Eq. 20-21), rather than a full batch EM sweep.

Model (Sertoglu Eq. 1-3; thesis Eq. 3.1, notation mapped)
----------------------------------------------------------
For a patch vector ``x`` of length ``n`` (one overlapping subregion,
all channels):

.. code-block:: text

    w_k  ~ N(0, gamma_d^{-1} I)        # dictionary atoms d_k; Sertoglu eta
    pi_k ~ Beta(alpha*gamma/K, alpha*(1-gamma/K))   # beta process
    u_A  ~ N(0, gamma_w^{-1} I_A)      # active patch weights (Sertoglu c,
                                       # lambda); inactive weights are 0
    z_k  ~ Bernoulli(pi_k)             # atom on/off switches
    x    ~ N(D Z u, sigma^2 I)         # Z = diag(z);   gamma_eps = sigma^{-2}

with ``alpha`` the beta-process concentration (thesis ``beta`` in
Algorithm 6) and ``gamma`` the prior expected number of active atoms
per patch, i.e. ``sum_k z_k ~ Poisson(gamma)`` marginally and the
prior mean of each ``pi_k`` is ``pi0 = gamma / K`` (the thesis'
"initial sparsity fraction" ``pi0``, §3.1.2).  ``D`` is ``n x K``.

Masked observations
-------------------
Sertoglu derives the algorithm for fully observed patches.  The
thesis (§3.1, Eq. 3.1) instead has a subsampling operator
``Phi``: only observed entries ``x_o`` (``Phi``-selected rows)
enter the likelihood.  This implementation follows the thesis: all
inner products in the sparse-coding score (Sertoglu Eq. 12) and in
the dictionary M-step (Eq. 15/19, thesis Eq. 3.4-3.7) are taken over
observed rows only.  For a fully observed patch this reduces
exactly to Sertoglu's equations.  The dictionary proposal is then
row-wise (one ``K x K`` system per patch row, grouped by identical
observation pattern across the batch); with a full mask every row
shares one system, recovering Eq. 15.

Sparse coding (selective E-step, Sertoglu Algorithm 1 / Eq. 12)
----------------------------------------------------------------
Greedily grow the support ``A``.  With ``q(u_A) = N(mu_A, Sigma_A)``,
``Sigma_A = (gamma_w I + D_{A,o}^T D_{A,o} / sigma^2)^{-1}``,
``mu_A = Sigma_A D_{A,o}^T x_o / sigma^2`` and residual
``r_A = x_o - D_{A,o} mu_A``, atom ``j`` scores

.. code-block:: text

    xi_j^+ - xi_j^- = [ (r_A^T d_j)^2 + d_j^T D_A Sigma_A D_A^T d_j ]
                      / ( 2 sigma^2 (gamma_w sigma^2 + ||d_j,o||^2) )
                      - 0.5 * log(1 + ||d_j,o||^2 / (gamma_w sigma^2))
                      + digamma(a_j) - digamma(b_j)

(all inner products over observed rows) and is added iff the best
score is ``> 0``.  ``a_j, b_j`` are the current ``q(pi_j)`` Beta
parameters (Sertoglu Eq. 7-8 give the digamma terms).

Dictionary / pi updates (online, Sertoglu Eq. 19-21)
-----------------------------------------------------
With ``N`` the total number of patches and ``C_t`` the batch:

.. code-block:: text

    a'_k = alpha*pi0       + (N/|C_t|) * sum_{i in C_t} z_ik
    b'_k = alpha*(1-pi0)   + (N/|C_t|) * sum_{i in C_t} (1 - z_ik)
    a    <- (1-rho) a + rho a'      (likewise b)

    B_t  = gamma_d sigma^2 (|C_t|/N) I + sum_{i in C_t} Z_i (mu_i mu_i^T + Sigma_i) Z_i
    D'_t = (sum_i x_i mu_i^T Z_i) B_t^{-1}          (row-wise if masked)
    D    <- (1-rho) D + rho D'_t                    (thesis Eq. 3.8)

and ``rho_t = (t0 + t)^{-kappa}`` (Sertoglu §3.2.2; default
``t0=10, kappa=0.75``), or a constant ``rho0`` if
``schedule="constant"`` (the thesis' ``rho0`` is such an initial
learning rate, §3.1.2).

Deviations / choices relative to the sources (documented deliberately)
-----------------------------------------------------------------------
* Dictionary columns are normalised to unit norm after each update
  (thesis §3.2.4.2, which notes this departs from the strict Gaussian
  prior of Eq. 3.1c).  ``normalize_dictionary=False`` keeps the pure
  Sertoglu MAP update.
* Precisions ``gamma_d, gamma_w, gamma_eps`` are fixed by default
  (Sertoglu takes ``sigma^2`` from an external noise estimator).
  Thesis §3.2.4.3 refers to updating them "according to [147]" but
  [147] (Sertoglu) fixes them; ``update_precisions=True`` therefore
  applies complete-data M-step estimates, blended with the same
  ``rho_t`` but in log-space (geometric blending, so multiplicative
  errors correct symmetrically):
  ``sigma^2`` from the expected observed residual
  ``||x_o - D_o mu||^2 + tr(D_{A,o} Sigma_A D_{A,o}^T)``;
  ``gamma_w`` from the *active* weights' second moment
  ``sum_i E||u_{A_i}||^2 / sum_i |A_i|`` (inactive weights are 0 in
  this formulation — including a prior-echo term for them would make
  the estimate a near-no-op anchored at the initial value);
  ``gamma_d`` from the stored dictionary's entry variance — only
  when ``normalize_dictionary=False`` (with column normalisation on,
  the stored entry variance is identically ``1/n`` and ``gamma_d``
  is redundant, so it is frozen; its posterior-covariance term is
  ignored either way).  Off by default.
* ``q(pi_k)`` is initialised with ``pi_init_counts`` pseudo-patches
  at the prior rate ``pi0``.  Initialising from the prior alone
  (``a = alpha*pi0 ~ 0.01``) makes ``digamma(a)-digamma(b)`` so
  negative that no atom ever switches on; the pseudo-counts are
  the counts Algorithm 1 takes from "the previous iteration".
* Data are internally scaled by ``data_scale`` (RMS of observed
  entries by default) so the precision defaults are dimensionless
  and transfer between e.g. 8-bit TIFFs and EDS counts.  Precisions
  and ``sigma`` are in scaled units; `dictionary_` is in scaled
  units.  Reconstructions are returned in the original units.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.special import digamma

from .patches import (
    PatchGrid,
    _as_bool_mask,
    _as_float64,
    _as_int,
    _as_patch_size,
    as_cube,
    as_mask,
    fold_patches,
    unwrap_batch,
)

__all__ = [
    "BPFAEM",
    "BPFAEMResult",
    "SparseCodeResult",
    "reconstruct",
    "sparse_code_batch",
]


def _finite_float(value, name: str) -> float:
    """``value`` as a finite float, rejecting bools/strings/NaN/inf."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a number, got bool.")
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}.")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return out


def _positive_float(value, name: str) -> float:
    out = _finite_float(value, name)
    if out <= 0:
        raise ValueError(f"{name} must be positive and finite, got {value!r}.")
    return out


def _as_bool_flag(value, name: str) -> bool:
    """Validate a boolean flag (bool or 0/1 int; strings are rejected)."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and value in (0, 1):
        return bool(value)
    raise TypeError(f"{name} must be a bool, got {value!r}.")


def _check_batch(X, M, n_expected: int | None = None):
    """Validate a patch batch; return ``(X_float64, M_bool)``."""
    X = _as_float64(X, "X")
    if X.ndim != 2:
        raise ValueError(f"patch batch must be 2-D (B, n), got shape {X.shape}.")
    if X.shape[0] < 1:
        raise ValueError("patch batch must contain at least one patch.")
    if n_expected is not None and X.shape[1] != n_expected:
        raise ValueError(
            f"patch length {X.shape[1]} does not match expected {n_expected}."
        )
    if M is None:
        M = np.isfinite(X)
    else:
        M = _as_bool_mask(M)
        if M.shape != X.shape:
            raise ValueError(f"mask shape {M.shape} != patch batch shape {X.shape}.")
    X = np.where(M, X, 0.0)
    # Non-finite observed entries cannot enter a Gaussian likelihood.
    if not np.all(np.isfinite(X[M])):
        raise ValueError("observed patch entries must be finite.")
    return X, M


@dataclass
class SparseCodeResult:
    """Result of sparse-coding one batch of patches."""

    weights: np.ndarray  # (B, K) posterior-mean weights (0 off support)
    supports: list  # list of (s_i,) int arrays of active atom indices
    covariances: list  # list of (s_i, s_i) posterior covariances Sigma_S
    z: np.ndarray  # (B, K) bool atom switches
    predictions: np.ndarray  # (B, n) D @ weights^T predictions


def sparse_code_batch(
    X: np.ndarray,
    M: np.ndarray,
    D: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    *,
    gamma_w: float,
    sigma2: float,
    max_atoms: int | None = None,
) -> SparseCodeResult:
    """Selective-EM sparse coding of a patch batch (Algorithm 6 / Eq. 12).

    Parameters
    ----------
    X, M:
        ``(B, n)`` patch batch and boolean observation mask
        (``True`` = observed).  Unobserved entries of ``X`` are ignored.
    D:
        Dictionary of shape ``(n, K)``.
    a, b:
        ``q(pi_k) = Beta(a_k, b_k)`` parameters, shape ``(K,)``.
    gamma_w:
        Weight precision (Sertoglu ``lambda``).
    sigma2:
        Noise variance (``gamma_eps^{-1}``).
    max_atoms:
        Optional cap ``L`` on the support size per patch (thesis
        §3.1.2); ``None`` allows up to ``K``.

    Returns the posterior-mean weights on the selected supports.
    The greedy loop is vectorised across the batch: every
    still-active patch has the same support size at the start of
    each round, so batched solves give each patch's Eq. 12 scores.
    """
    D = _as_float64(D, "D")
    if D.ndim != 2:
        raise ValueError(f"D must be 2-D (n, K), got shape {D.shape}.")
    if not np.all(np.isfinite(D)):
        raise ValueError("dictionary entries must be finite.")
    n, K = D.shape
    if n < 1 or K < 1:
        raise ValueError(
            f"D must have at least one row and one atom, got shape {D.shape}."
        )
    X, M = _check_batch(X, M, n_expected=n)
    a = _as_float64(a, "a")
    b = _as_float64(b, "b")
    if a.shape != (K,) or b.shape != (K,):
        raise ValueError(f"a/b must have shape ({K},), got {a.shape} / {b.shape}.")
    # NaN/inf must be rejected explicitly: a <= 0 is False for NaN, and
    # a single non-finite digamma term would poison argmax for the
    # whole batch (silently empty supports).
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("Beta parameters a, b must be finite.")
    if np.any(a <= 0) or np.any(b <= 0):
        raise ValueError("Beta parameters a, b must be positive.")
    gamma_w = _positive_float(gamma_w, "gamma_w")
    sigma2 = _positive_float(sigma2, "sigma2")
    if max_atoms is None:
        max_atoms = K
    else:
        max_atoms = _as_int(max_atoms, "max_atoms")
        if not 1 <= max_atoms <= K:
            raise ValueError(f"max_atoms must be in [1, {K}], got {max_atoms}.")

    B = X.shape[0]
    arange_B = np.arange(B)
    arange_K = np.arange(K)
    delta = digamma(a) - digamma(b)  # (K,) Eq. 12 digamma difference

    Xm = np.where(M, X, 0.0)
    g = Xm @ D  # (B, K) D_o^T x_o per patch

    # Masked Gram matrices G_b = D_{o_b}^T D_{o_b}, shape (B, K, K).
    # NOTE: G itself is (B, K, K) float64 — 64 MB at the defaults
    # (B=512, K=128), ~1 GB at K=512. Keep the full-mask case as a
    # broadcast view (no copy); all uses below are read-only advanced
    # indexing, which materialises only the small blocks it touches.
    if np.all(M):
        G = np.broadcast_to(D.T @ D, (B, K, K))
    else:
        G = np.empty((B, K, K), dtype=np.float64)
        # Chunk the batch so the (chunk, n, K) workspace stays bounded.
        chunk = max(1, int(4_000_000 // max(1, n * K)))
        for s0 in range(0, B, chunk):
            s1 = min(s0 + chunk, B)
            Db = D[None, :, :] * M[s0:s1, :, None]  # rows zeroed where unobserved
            G[s0:s1] = Db.transpose(0, 2, 1) @ D[None, :, :]
    norms = np.diagonal(G, axis1=1, axis2=2).copy()  # (B, K) ||d_j,o||^2
    lam_s2 = gamma_w * sigma2
    log_term = -0.5 * np.log1p(norms / lam_s2)
    denom = 2.0 * sigma2 * (lam_s2 + norms)

    support_idx = np.full((B, max_atoms), -1, dtype=np.int64)
    lengths = np.zeros(B, dtype=np.int64)
    finished = ~M.any(axis=1)  # patches with no observed entry stay empty
    eye_cache: dict[int, np.ndarray] = {}

    def _posterior(s: int):
        """Batched (Sigma_A, mu_A) for supports of size ``s`` (padded)."""
        if s == 0:
            return None, None
        valid = support_idx[:, :s] >= 0
        idx = np.where(valid, support_idx[:, :s], 0)
        GAA = G[arange_B[:, None, None], idx[:, :, None], idx[:, None, :]]
        # Padded (phantom) slots of already-finished patches must not
        # couple into the system: zero their Gram rows/cols and g, so
        # they decouple as gamma_w * I and the valid block is the exact
        # posterior on that patch's support.
        GAA = GAA * valid[:, :, None] * valid[:, None, :]
        if s not in eye_cache:
            eye_cache[s] = np.eye(s)
        A_mat = gamma_w * eye_cache[s][None] + GAA / sigma2
        Sigma = np.linalg.inv(A_mat)
        gA = np.where(valid, g[arange_B[:, None], idx], 0.0)  # (B, s)
        mu = np.einsum("bij,bj->bi", Sigma, gA / sigma2)
        return Sigma, mu

    for s in range(max_atoms):
        active = ~finished
        if not active.any():
            break
        if s == 0:
            corr = g
            quad = np.zeros((B, K), dtype=np.float64)
        else:
            Sigma, mu = _posterior(s)
            idx = np.where(support_idx[:, :s] >= 0, support_idx[:, :s], 0)
            Gcols = G[arange_B[:, None, None], arange_K[None, :, None], idx[:, None, :]]
            corr = g - np.einsum("bks,bs->bk", Gcols, mu)
            quad = np.einsum("bks,bks->bk", Gcols @ Sigma, Gcols)
        score = (corr * corr + quad) / denom + log_term + delta[None, :]
        if s > 0:
            idx = np.where(support_idx[:, :s] >= 0, support_idx[:, :s], 0)
            np.put_along_axis(score, idx, -np.inf, axis=1)
        score[finished] = -np.inf
        j_max = np.argmax(score, axis=1)
        best = score[arange_B, j_max]
        add = active & (best > 0)
        if not add.any():
            finished[active] = True
            break
        finished[active & (best <= 0)] = True
        support_idx[add, s] = j_max[add]
        lengths[add] += 1

    weights = np.zeros((B, K), dtype=np.float64)
    z = np.zeros((B, K), dtype=bool)
    supports: list[np.ndarray] = [
        support_idx[i, : int(lengths[i])].copy() for i in range(B)
    ]
    covariances: list[np.ndarray] = [
        np.empty((0, 0), dtype=np.float64) for _ in range(B)
    ]
    # Final posterior under each patch's full support, grouped by
    # support length. Each group is solved exactly on its own support:
    # padding shorter supports to a common size (e.g. with a phantom
    # atom 0) would couple the phantom into the system and corrupt
    # mu/Sigma for those patches, breaking the per-signal
    # independence of Algorithm 6 (thesis Sec. 3.2.2.1). Support
    # slots 0..s-1 are all filled for patches of length s.
    for s in np.unique(lengths[lengths > 0]):
        s = int(s)
        batch_idx = np.flatnonzero(lengths == s)
        supp_b = support_idx[batch_idx[:, None], np.arange(s)[None, :]]
        GAA = G[batch_idx[:, None, None], supp_b[:, :, None], supp_b[:, None, :]]
        Sigma_b = np.linalg.inv(gamma_w * np.eye(s)[None] + GAA / sigma2)
        gA = g[batch_idx[:, None], supp_b]
        mu_b = np.einsum("bij,bj->bi", Sigma_b, gA / sigma2)
        for row, i in enumerate(batch_idx):
            supp = supports[i]
            covariances[i] = Sigma_b[row].copy()
            weights[i, supp] = mu_b[row]
            z[i, supp] = True
    predictions = weights @ D.T
    return SparseCodeResult(
        weights=weights, supports=supports, covariances=covariances,
        z=z, predictions=predictions,
    )


def _dictionary_proposal(X, M, codes: SparseCodeResult, prior_scale: float):
    """Batch-restricted MAP dictionary proposal (Eq. 15/19, row-wise masked).

    Rows sharing the same observation pattern over the batch share
    one ``K x K`` system; with a full mask there is a single system.
    """
    n = X.shape[1]
    K = codes.weights.shape[1]
    # Numerator: sum_i x_i mu_i^T Z_i  (weights are 0 off-support).
    Num = np.where(M, X, 0.0).T @ codes.weights  # (n, K)
    patterns: dict[bytes, list[int]] = {}
    for p in range(n):
        patterns.setdefault(M[:, p].tobytes(), []).append(p)
    Dprop = np.zeros((n, K), dtype=np.float64)
    eye = np.eye(K)
    for rows in patterns.values():
        rows_arr = np.asarray(rows)
        patch_idx = np.flatnonzero(M[:, rows_arr[0]])
        Bmat = prior_scale * eye.copy()
        for i in patch_idx:
            supp = codes.supports[i]
            if supp.size == 0:
                continue
            mu = codes.weights[i, supp]
            block = np.outer(mu, mu) + codes.covariances[i]
            Bmat[np.ix_(supp, supp)] += block
        rhs = Num[rows_arr].T  # (K, len(rows))
        Dprop[rows_arr] = np.linalg.solve(Bmat, rhs).T
    return Dprop


@dataclass
class BPFAEMResult:
    """Result of :meth:`BPFAEM.fit_reconstruct` / :func:`reconstruct`."""

    reconstruction: np.ndarray  # same shape as the input data, original units
    model: BPFAEM
    dictionary: np.ndarray  # (n, K) in internally-scaled units (see BPFAEM)
    data_scale: float
    history: list = field(default_factory=list)


class BPFAEM:
    """Online BPFA-EM dictionary learning with mini-batch updates.

    Parameters (thesis §3.1.2 names in brackets)
    --------------------------------------------
    K:
        Number of dictionary elements.
    patch_size:
        Square (int) or ``(ph, pw)`` spatial patch shape ``B``.
        Patches always span all channels of a cube.
    batch_size: [Nbatch]
        Patches per mini-batch ``|C_t|``.
    n_epochs: [Nepoch]
        Full passes used by :meth:`fit`.
    step:
        Patch-origin stride (see :class:`~bpfa_em.patches.PatchGrid`).
    alpha:
        Beta-process concentration (thesis ``beta`` in Algorithm 6).
    gamma:
        Prior expected active atoms per patch; ``pi0 = gamma/K``.
    pi0:
        Alternative to ``gamma``: initial sparsity fraction.
        Overrides ``gamma`` when given.
    sigma:
        Noise std in internally-scaled units (``gamma_eps^{-1/2}``).
    gamma_eps, gamma_w, gamma_d:
        Precisions of the noise, weights (Sertoglu ``lambda``) and
        dictionary atoms (Sertoglu ``eta``), in scaled units.
        ``gamma_eps`` overrides ``sigma`` when given.
    schedule, rho0, t0, kappa:
        Learning-rate schedule ``rho_t``: ``"power"`` (Sertoglu
        ``(t0+t)^{-kappa}``) or ``"constant"`` (``rho0``, thesis
        §3.1.2).  [rho0 is the thesis' initial learning rate.]
    sampling:
        ``"permutation"`` (shuffled pass without replacement,
        thesis §3.2.1.1) or ``"random"`` (with replacement).
    max_atoms: [L]
        Optional support-size cap in sparse coding.
    normalize_dictionary:
        Unit-normalise dictionary columns after each update
        (thesis §3.2.4.2; default) or not (pure Sertoglu Eq. 19).
    update_precisions:
        Also update ``gamma_d/gamma_w/gamma_eps`` by their
        complete-data M-step estimates, log-blended by ``rho_t``
        (see module docstring): ``gamma_eps`` from the expected
        observed residual, ``gamma_w`` from active weights only,
        ``gamma_d`` from the stored dictionary (frozen while
        ``normalize_dictionary=True``, where it is redundant).
    pi_init_counts:
        Pseudo-patches at rate ``pi0`` used to initialise
        ``q(pi_k)``; ``None`` (default) uses ``batch_size``.
    init:
        ``"patches"`` (random observed patches, unit-normalised;
        default) or ``"random"`` (Gaussian) dictionary initialisation.
    dictionary:
        Optional fixed initial dictionary ``(n, K)`` in scaled units.
    data_scale:
        Positive float fixing the internal scaling (scaled data =
        data / data_scale), or ``None`` (default) for the RMS of the
        first observed batch.  A supplied ``dictionary`` is assumed
        to already be in scaled units; with one, ``None`` means 1.0.
    seed:
        Int seed or ``np.random.Generator``.
    verbose:
        Print one line per batch.

    Attributes after fitting: ``dictionary_``, ``a_``, ``b_``,
    ``pi_mean_``, ``data_scale_``, ``history_``, ``t_`` (number of
    mini-batch updates taken), ``gamma_d_`` etc. (live precisions).
    """

    def __init__(
        self,
        K: int = 128,
        patch_size: int | tuple[int, int] = 8,
        batch_size: int = 512,
        n_epochs: int = 2,
        step: int = 1,
        *,
        alpha: float = 1.0,
        gamma: float = 1.0,
        pi0: float | None = None,
        sigma: float = 0.1,
        gamma_eps: float | None = None,
        gamma_w: float = 0.1,
        gamma_d: float = 1.0,
        schedule: str = "power",
        rho0: float = 0.5,
        t0: float = 10.0,
        kappa: float = 0.75,
        sampling: str = "permutation",
        max_atoms: int | None = None,
        normalize_dictionary: bool = True,
        update_precisions: bool = False,
        pi_init_counts: int | None = None,
        init: str = "patches",
        dictionary: np.ndarray | None = None,
        data_scale: float | None = None,
        seed: int | np.random.Generator = 0,
        verbose: bool = False,
    ):
        self.K = _as_int(K, "K")
        if self.K < 1:
            raise ValueError(f"K must be >= 1, got {self.K}.")
        self.patch_size = patch_size  # validated by PatchGrid at fit time
        self.batch_size = _as_int(batch_size, "batch_size")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        self.n_epochs = _as_int(n_epochs, "n_epochs")
        if self.n_epochs < 0:
            raise ValueError("n_epochs must be >= 0.")
        self.step = _as_int(step, "step")
        if self.step < 1:
            raise ValueError("step must be >= 1.")
        self.alpha = _positive_float(alpha, "alpha")
        if pi0 is not None:
            # Validate gamma even though pi0 overrides it, so an
            # invalid explicit gamma is not silently ignored.
            _positive_float(gamma, "gamma")
            pi0 = _finite_float(pi0, "pi0")
            if not 0.0 < pi0 < 1.0:
                raise ValueError(f"pi0 must be in (0, 1), got {pi0!r}.")
            self.gamma = self.K * pi0
        else:
            self.gamma = _positive_float(gamma, "gamma")
            if self.gamma >= self.K:
                raise ValueError(
                    f"gamma ({self.gamma}) must be < K ({self.K}) so that "
                    "pi0 = gamma/K is a probability; use pi0 instead."
                )
        self.pi0 = self.gamma / self.K
        if gamma_eps is not None:
            # Validate sigma even though gamma_eps overrides it.
            _positive_float(sigma, "sigma")
            self.sigma2_ = 1.0 / _positive_float(gamma_eps, "gamma_eps")
        else:
            self.sigma2_ = _positive_float(sigma, "sigma") ** 2
        # sigma**2 can still underflow to 0 (sigma=1e-200) or overflow
        # to inf (sigma=1e200) even though sigma itself is valid;
        # reject here instead of failing later inside sparse coding.
        if not math.isfinite(self.sigma2_) or self.sigma2_ <= 0:
            raise ValueError(
                "sigma/gamma_eps imply a zero or non-finite sigma^2 "
                f"({self.sigma2_!r}); choose sigma in a moderate range."
            )
        self.gamma_w_ = _positive_float(gamma_w, "gamma_w")
        self.gamma_d_ = _positive_float(gamma_d, "gamma_d")
        if schedule not in ("power", "constant"):
            raise ValueError(f'schedule must be "power" or "constant", got {schedule!r}.')
        self.schedule = schedule
        self.rho0 = _finite_float(rho0, "rho0")
        if not 0.0 < self.rho0 <= 1.0:
            raise ValueError(f"rho0 must be in (0, 1], got {rho0!r}.")
        self.t0 = _finite_float(t0, "t0")
        if self.t0 < 0:
            raise ValueError(f"t0 must be >= 0, got {t0!r}.")
        self.kappa = _finite_float(kappa, "kappa")
        if not 0.5 < self.kappa <= 1.0:
            raise ValueError(
                f"kappa must be in (0.5, 1] (Sertoglu §3.2.2), got {kappa!r}."
            )
        if sampling not in ("permutation", "random"):
            raise ValueError(f'sampling must be "permutation" or "random", got {sampling!r}.')
        self.sampling = sampling
        if max_atoms is not None:
            max_atoms = _as_int(max_atoms, "max_atoms")
            if not 1 <= max_atoms <= self.K:
                raise ValueError(f"max_atoms must be in [1, {self.K}].")
        self.max_atoms = max_atoms
        self.normalize_dictionary = _as_bool_flag(
            normalize_dictionary, "normalize_dictionary")
        self.update_precisions = _as_bool_flag(
            update_precisions, "update_precisions")
        if pi_init_counts is not None:
            pi_init_counts = _as_int(pi_init_counts, "pi_init_counts")
            if pi_init_counts < 0:
                raise ValueError("pi_init_counts must be >= 0.")
        self.pi_init_counts = pi_init_counts
        if init not in ("patches", "random"):
            raise ValueError(f'init must be "patches" or "random", got {init!r}.')
        self.init = init
        if data_scale is not None:
            data_scale = _positive_float(data_scale, "data_scale")
        self._data_scale_param = data_scale
        self.verbose = _as_bool_flag(verbose, "verbose")
        self.rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)

        # Learned state (set on first use).
        self.dictionary_ = None
        self.a_ = None
        self.b_ = None
        self.data_scale_ = None
        self.history_: list[dict] = []
        self.t_ = 0
        self._n_total = None
        self._grid: PatchGrid | None = None
        if dictionary is not None:
            D = _as_float64(dictionary, "dictionary")
            if D.ndim != 2 or D.shape[1] != self.K:
                raise ValueError(
                    f"dictionary must have shape (n, {self.K}), got {D.shape}."
                )
            if not np.all(np.isfinite(D)):
                raise ValueError("dictionary entries must be finite.")
            self.dictionary_ = D.copy()
            self.data_scale_ = data_scale if data_scale is not None else 1.0
            # Honour an explicit pi_init_counts here too (the
            # _ensure_state path below already does); previously the
            # supplied-dictionary path always used batch_size.
            pseudo = (
                self.pi_init_counts
                if self.pi_init_counts is not None
                else self.batch_size
            )
            self._init_pi(pseudo=int(pseudo))

    # -- properties -------------------------------------------------------
    @property
    def pi_mean_(self) -> np.ndarray | None:
        """Posterior mean ``a/(a+b)`` of each ``pi_k`` (``None`` before init)."""
        if self.a_ is None:
            return None
        return self.a_ / (self.a_ + self.b_)

    @property
    def sigma_(self) -> float:
        return math.sqrt(self.sigma2_)

    def _rho(self, t: int) -> float:
        """Learning rate for update number ``t`` (1-based)."""
        if self.schedule == "constant":
            return self.rho0
        return float((self.t0 + t) ** (-self.kappa))

    def _init_pi(self, pseudo: int):
        self.a_ = self.alpha * self.pi0 + self.pi0 * pseudo * np.ones(self.K)
        self.b_ = (
            self.alpha * (1.0 - self.pi0)
            + (1.0 - self.pi0) * pseudo * np.ones(self.K)
        )

    def _ensure_state(self, n: int, X_first=None, M_first=None):
        if self.dictionary_ is not None:
            if self.dictionary_.shape[0] != n:
                raise ValueError(
                    f"patch length {n} does not match dictionary rows "
                    f"{self.dictionary_.shape[0]}."
                )
            return
        if self.data_scale_ is None:
            if self._data_scale_param is not None:
                self.data_scale_ = self._data_scale_param
            elif X_first is not None:
                obs = np.asarray(X_first)[_as_bool_mask(M_first)] if M_first is not None else np.asarray(X_first).ravel()
                # Non-finite entries marked observed must not poison
                # the RMS (NaN would silently fall back to scale 1.0).
                obs = _as_float64(obs[np.isfinite(obs)], "observed entries")
                if obs.size:
                    # Max-abs-scaled RMS: squaring raw entries overflows
                    # to inf for |x| ~ 1e200, silently locking the
                    # scale at inf (scaled data all becomes 0).
                    amax = float(np.max(np.abs(obs)))
                    rms = (
                        amax * float(np.sqrt(np.mean((obs / amax) ** 2)))
                        if amax > 0 else 0.0
                    )
                else:
                    rms = 0.0
                self.data_scale_ = rms if rms > 0 else 1.0
            else:
                self.data_scale_ = 1.0
        pseudo = self.pi_init_counts if self.pi_init_counts is not None else self.batch_size
        self._init_pi(pseudo=int(pseudo))
        if self.init == "patches" and X_first is not None:
            Xs = np.asarray(X_first, dtype=np.float64) / self.data_scale_
            Ms = (_as_bool_mask(M_first) & np.isfinite(Xs)) if M_first is not None else np.isfinite(Xs)
            take = min(self.K, Xs.shape[0])
            idx = self.rng.choice(Xs.shape[0], size=take, replace=False)
            D = np.zeros((n, self.K), dtype=np.float64)
            D[:, :take] = np.where(Ms[idx], Xs[idx], 0.0).T
            if take < self.K:
                D[:, take:] = self.rng.standard_normal((n, self.K - take)) * 0.1
        else:
            D = self.rng.standard_normal((n, self.K)) * 0.1
        norms = np.linalg.norm(D, axis=0)
        ok = norms > 0
        D[:, ok] /= norms[ok]
        D[:, ~ok] = self.rng.standard_normal((n, int((~ok).sum()))) * 0.1
        norms = np.linalg.norm(D, axis=0)
        D[:, norms > 0] /= norms[norms > 0]
        self.dictionary_ = D

    # -- core online step ---------------------------------------------------
    def partial_fit(self, X, M=None, *, n_total_patches: int | None = None, epoch: int | None = None):
        """One online mini-batch update (sparse-code, then update ``D``/``pi``).

        This is the streaming entry point: repeatedly call it with
        successive mini-batches of patches as data streams in
        (Wells §3.1.1/§3.2).  The iteration counter (and hence
        ``rho_t``) advances across calls.

        Parameters
        ----------
        X:
            ``(B, n)`` patch batch in *original* units.
        M:
            ``(B, n)`` boolean observation mask; ``None`` = finite entries.
        n_total_patches:
            Total patch count ``N`` of the dataset this batch is drawn
            from (Sertoglu Eq. 17/19/20 scaling).  Defaults to the
            stored value, else this batch size (streaming batches
            treated as full datasets).  Must be ``>= B``.
        epoch:
            Optional epoch label recorded in ``history_``.
        """
        X_raw = _as_float64(X, "X")
        if X_raw.ndim != 2:
            raise ValueError(f"X must be 2-D (B, n), got shape {X_raw.shape}.")
        if X_raw.shape[0] < 1:
            # Validate before _ensure_state so a rejected batch does
            # not initialise (and lock in) dictionary/data_scale_ state.
            raise ValueError("patch batch must contain at least one patch.")
        M_raw = np.isfinite(X_raw) if M is None else _as_bool_mask(M)
        if M_raw.shape != X_raw.shape:
            raise ValueError(f"mask shape {M_raw.shape} != X shape {X_raw.shape}.")
        B, n = X_raw.shape
        if n < 1:
            # Before _n_total assignment/_ensure_state, for the same
            # no-state-mutation reason as the empty-batch check above.
            raise ValueError("patch batch must have patch length >= 1.")
        if n_total_patches is not None:
            n_total_patches = _as_int(n_total_patches, "n_total_patches")
            if n_total_patches < B:
                raise ValueError(
                    f"n_total_patches ({n_total_patches}) must be >= batch size ({B})."
                )
            self._n_total = n_total_patches
        N = self._n_total if self._n_total is not None else B
        if B > N:
            raise ValueError(
                f"batch size ({B}) exceeds stored n_total_patches ({N}); "
                "pass n_total_patches= for this dataset."
            )

        self._ensure_state(n, X_raw, M_raw)
        Xs = np.where(M_raw, X_raw, 0.0) / self.data_scale_
        Ms = M_raw & np.isfinite(Xs)

        codes = sparse_code_batch(
            Xs, Ms, self.dictionary_, self.a_, self.b_,
            gamma_w=self.gamma_w_, sigma2=self.sigma2_,
            max_atoms=self.max_atoms,
        )
        rho = self._rho(self.t_ + 1)
        prior_scale = self.gamma_d_ * self.sigma2_ * (B / N)
        Dprop = _dictionary_proposal(Xs, Ms, codes, prior_scale)
        D_old = self.dictionary_
        D_new = (1.0 - rho) * D_old + rho * Dprop
        if self.normalize_dictionary:
            norms = np.linalg.norm(D_new, axis=0)
            good = norms > 1e-12
            D_new[:, good] /= norms[good]
            if not good.all():
                old_norms = np.linalg.norm(D_old, axis=0)
                bad = ~good
                keep = old_norms[bad] > 1e-12
                cols = np.flatnonzero(bad)
                D_new[np.ix_(np.arange(n), cols[keep])] = (
                    D_old[:, cols[keep]] / old_norms[cols[keep]]
                )
        self.dictionary_ = D_new

        # Stochastic pi update (Sertoglu Eq. 20-21).
        zsum = codes.z.sum(axis=0).astype(np.float64)
        a_hat = self.alpha * self.pi0 + (N / B) * zsum
        b_hat = self.alpha * (1.0 - self.pi0) + (N / B) * (B - zsum)
        self.a_ = (1.0 - rho) * self.a_ + rho * a_hat
        self.b_ = (1.0 - rho) * self.b_ + rho * b_hat

        if self.update_precisions:
            self._update_precisions(Xs, Ms, codes, rho, D_old, D_new)

        resid = np.where(Ms, Xs - codes.predictions, 0.0)
        n_obs = int(Ms.sum())
        entry = {
            "iteration": self.t_ + 1,
            "epoch": epoch,
            "batch_size": int(B),
            "rho": float(rho),
            "observed_mse_scaled": float(np.sum(resid ** 2) / n_obs) if n_obs else float("nan"),
            "mean_atoms_per_patch": float(codes.z.sum(axis=1).mean()),
            "active_atoms": int(np.count_nonzero(codes.z.any(axis=0))),
            "sigma_scaled": float(self.sigma_),
        }
        self.t_ += 1
        self.history_.append(entry)
        if self.verbose:
            print(
                f"batch {entry['iteration']}: rho={rho:.4g} "
                f"mse={entry['observed_mse_scaled']:.4g} "
                f"atoms/patch={entry['mean_atoms_per_patch']:.2f} "
                f"active={entry['active_atoms']}/{self.K}",
                flush=True,
            )
        return self

    def _update_precisions(self, Xs, Ms, codes, rho, D_old, D_new):
        """Complete-data M-step precision estimates, log-``rho``-blended.

        ``sigma2``: expected observed residual variance
        ``||x_o - D_o mu||^2 + tr(D_{A,o} Sigma_A D_{A,o}^T)`` per
        observed entry.  ``gamma_w``: active weights only,
        ``(sum_i |A_i|) / (sum_i E||u_{A_i}||^2)`` — inactive weights
        are identically 0 in this formulation, so adding their prior
        variance ``(K-|A_i|)/gamma_w`` (as a full-K-vector model
        would) would anchor the estimate at its initial value.
        ``gamma_d``: ``1 / mean(D_new^2)`` over the *stored*
        dictionary, and only when ``normalize_dictionary`` is off —
        with unit-norm columns the stored entry variance is
        identically ``1/n``, making ``gamma_d`` redundant (frozen).
        All blends are geometric:
        ``theta <- theta^(1-rho) * theta_hat^rho``.
        """
        def _blend(theta: float, hat: float) -> float:
            return math.exp((1.0 - rho) * math.log(theta) + rho * math.log(hat))

        resid2 = 0.0
        n_obs = 0
        w_second = 0.0
        n_active = 0
        for i in range(Xs.shape[0]):
            supp = codes.supports[i]
            obs = Ms[i]
            n_obs += int(obs.sum())
            r = Xs[i, obs] - codes.predictions[i, obs]
            resid2 += float(r @ r)
            if supp.size:
                Do = D_old[obs][:, supp]
                resid2 += float(np.sum(codes.covariances[i] * (Do.T @ Do)))
                w_second += float(codes.weights[i] @ codes.weights[i]) + float(
                    np.trace(codes.covariances[i])
                )
                n_active += int(supp.size)
        if n_obs:
            var_eps = resid2 / n_obs
            if var_eps > 0:
                self.sigma2_ = _blend(self.sigma2_, var_eps)
        if n_active and w_second > 0:
            # Active-only second moment per active weight.
            self.gamma_w_ = _blend(self.gamma_w_, n_active / w_second)
        if not self.normalize_dictionary:
            var_d = float(np.mean(D_new ** 2)) if D_new.size else 0.0
            if var_d > 0:
                self.gamma_d_ = _blend(self.gamma_d_, 1.0 / var_d)

    # -- coding (no learning) ----------------------------------------------
    def sparse_code(self, X, M=None) -> SparseCodeResult:
        """Sparse-code a patch batch with the current dictionary/``q(pi)``.

        ``X`` is in original units; returned weights/predictions are
        in internally-scaled units.  Requires an initialised model
        (call :meth:`partial_fit`/:meth:`fit` first, or pass
        ``dictionary=`` to the constructor).  Non-finite entries are
        treated as unobserved, as in :meth:`partial_fit`, even if
        ``M`` marks them observed.
        """
        X_raw = _as_float64(X, "X")
        if X_raw.ndim != 2:
            raise ValueError(f"X must be 2-D (B, n), got shape {X_raw.shape}.")
        if self.dictionary_ is None:
            raise RuntimeError(
                "model is not initialised; call partial_fit/fit first "
                "or pass dictionary= to the constructor."
            )
        M_raw = np.isfinite(X_raw) if M is None else _as_bool_mask(M)
        if M_raw.shape != X_raw.shape:
            raise ValueError(
                f"mask shape {M_raw.shape} != X shape {X_raw.shape}."
            )
        self._ensure_state(X_raw.shape[1])
        Xs = np.where(M_raw, X_raw, 0.0) / self.data_scale_
        # Match partial_fit: non-finite entries are unobserved even
        # when the caller's mask marks them observed (otherwise the
        # low-level finite check in sparse_code_batch rejects them).
        Ms = M_raw & np.isfinite(Xs)
        return sparse_code_batch(
            Xs, Ms, self.dictionary_, self.a_, self.b_,
            gamma_w=self.gamma_w_, sigma2=self.sigma2_,
            max_atoms=self.max_atoms,
        )

    # -- image / cube level ---------------------------------------------------
    def _grid_for(self, data_shape, channels) -> PatchGrid:
        # The cache key must include patch_size/step: those attributes
        # are public and mutable, and keying only on shape/channels
        # silently ignored post-fit changes to them (using the stale
        # grid and its patch length instead of erroring / adapting).
        if (
            self._grid is not None
            and self._grid.shape == data_shape
            and self._grid.channels == channels
            and self._grid.patch_size == _as_patch_size(self.patch_size)
            and self._grid.step == _as_int(self.step, "step")
        ):
            return self._grid
        grid = PatchGrid(shape=data_shape, channels=channels,
                         patch_size=self.patch_size, step=self.step)
        if self.dictionary_ is not None and self.dictionary_.shape[0] != grid.patch_len:
            raise ValueError(
                f"patch_len {grid.patch_len} for this data does not match "
                f"dictionary rows {self.dictionary_.shape[0]}."
            )
        self._grid = grid
        return grid

    def fit(self, data, mask=None):
        """Train on an image/cube: ``n_epochs`` permutation passes (§3.2).

        ``data`` is ``(H, W)`` or ``(H, W, C)``; ``mask`` is ``None``
        (finite = observed), ``(H, W)`` (shared over channels) or
        ``(H, W, C)`` boolean.  No reconstruction is produced.
        """
        # batch_size/n_epochs are public attributes that may have
        # been mutated since construction; re-validate here so a
        # mutated 0/float fails clearly instead of as a range() error
        # (or, for negative values, a silently empty loop).
        batch_size = _as_int(self.batch_size, "batch_size")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        n_epochs = _as_int(self.n_epochs, "n_epochs")
        if n_epochs < 0:
            raise ValueError(f"n_epochs must be >= 0, got {n_epochs}.")
        data3, _ = as_cube(_as_float64(data, "data"))
        mask3 = as_mask(mask, data3.shape, data3)
        data3 = np.where(np.isfinite(data3), data3, 0.0)
        grid = self._grid_for(data3.shape[:2], data3.shape[2])
        self._grid = grid
        n_patches = grid.n_patches
        for epoch in range(1, n_epochs + 1):
            if self.sampling == "permutation":
                order = self.rng.permutation(n_patches)
                batches = [order[s:s + batch_size]
                           for s in range(0, n_patches, batch_size)]
            else:  # random with replacement, thesis §3.2.1.1 on-the-fly
                n_batches = math.ceil(n_patches / batch_size)
                batches = [self.rng.integers(0, n_patches, size=batch_size)
                           for _ in range(n_batches)]
            for indices in batches:
                Xb, Mb = unwrap_batch(data3, mask3, grid, indices)
                self.partial_fit(Xb, Mb, n_total_patches=n_patches, epoch=epoch)
        return self

    def reconstruct(self, data, mask=None) -> np.ndarray:
        """Reconstruct a full image/cube (final sparse-coding pass, §3.2.5).

        If the model has never been trained, :meth:`fit` is run first
        (with ``n_epochs``).  The output has the input's shape and
        units; input shape ``(H, W)`` stays 2-D.
        """
        batch_size = _as_int(self.batch_size, "batch_size")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        raw = _as_float64(data, "data")
        data3, was_2d = as_cube(raw)
        mask3 = as_mask(mask, data3.shape, data3)
        data3 = np.where(np.isfinite(data3), data3, 0.0)
        grid = self._grid_for(data3.shape[:2], data3.shape[2])
        if self.dictionary_ is None:
            self.fit(raw, mask)
            grid = self._grid
            if self.dictionary_ is None:
                # fit() ran zero epochs (n_epochs=0) so nothing was
                # learned; say so instead of the generic
                # "not initialised" error from sparse_code.
                raise RuntimeError(
                    "model has no dictionary to reconstruct with: no "
                    "training has run (n_epochs=0 and nothing fitted). "
                    "Train first (partial_fit/fit with n_epochs >= 1) "
                    "or pass dictionary= to the constructor."
                )
        oy_all, ox_all = grid.all_origins()
        recon3 = np.zeros(data3.shape, dtype=np.float64)
        counts = np.zeros(data3.shape[:2], dtype=np.int64)
        for s in range(0, grid.n_patches, batch_size):
            indices = np.arange(s, min(s + batch_size, grid.n_patches))
            Xb, Mb = unwrap_batch(data3, mask3, grid, indices)
            codes = self.sparse_code(Xb, Mb)  # handles internal scaling
            # Fold each chunk immediately: retaining every chunk's
            # predictions until the end would materialise
            # n_patches * patch_len floats (64x the data at step=1,
            # patch 8) and defeat the point of batching.
            folded, cnt = fold_patches(
                codes.predictions, oy_all[indices], ox_all[indices], grid
            )
            recon3 += folded * cnt[:, :, None]
            counts += cnt
        nz = counts > 0
        out = np.zeros_like(recon3)
        out[nz] = recon3[nz] / counts[nz, None]
        out *= self.data_scale_
        return out[:, :, 0] if was_2d else out

    def fit_reconstruct(self, data, mask=None) -> BPFAEMResult:
        """Train (``n_epochs`` passes) and reconstruct; wraps both steps."""
        self.fit(data, mask)
        rec = self.reconstruct(data, mask)
        return BPFAEMResult(
            reconstruction=rec, model=self,
            dictionary=self.dictionary_.copy(),
            data_scale=float(self.data_scale_), history=list(self.history_),
        )


def reconstruct(data, mask=None, **kwargs) -> BPFAEMResult:
    """Convenience: build a :class:`BPFAEM`, train, reconstruct.

    All ``kwargs`` go to :class:`BPFAEM`.  Returns a
    :class:`BPFAEMResult` whose ``reconstruction`` is in the input's
    shape/units.  Example::

        result = reconstruct(image, mask, K=64, patch_size=8,
                             batch_size=512, n_epochs=2, seed=0)
    """
    model = BPFAEM(**kwargs)
    return model.fit_reconstruct(data, mask)
