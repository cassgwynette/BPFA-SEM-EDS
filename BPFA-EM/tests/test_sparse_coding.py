"""Sparse coding checked against a direct dense evaluation of Eq. 12 /
Sertoglu Algorithm 1 (independent code path using slogdet/inv)."""
import numpy as np
from scipy.special import digamma

from bpfa_em.model import _dictionary_proposal, sparse_code_batch


def _brute_scores(x_o, D_o, A, mu_A, Sigma_A, a, b, gamma_w, sigma2):
    """xi_j^+ - xi_j^- for all j, computed with dense Gaussian formulas."""
    m = x_o.size
    base_mean = D_o[:, list(A)] @ mu_A if len(A) else np.zeros(m)
    resid_outer = np.outer(x_o - base_mean, x_o - base_mean)
    if len(A):
        DA = D_o[:, list(A)]
        scatter = DA @ Sigma_A @ DA.T + resid_outer
    else:
        scatter = resid_outer
    scores = np.empty(D_o.shape[1])
    sign, logdet0 = np.linalg.slogdet(sigma2 * np.eye(m))
    assert sign > 0
    for j in range(D_o.shape[1]):
        dj = D_o[:, j]
        S_plus = sigma2 * np.eye(m) + dj[:, None] @ dj[None, :] / gamma_w
        sign_p, logdet_p = np.linalg.slogdet(S_plus)
        assert sign_p > 0
        e_plus = -0.5 * (logdet_p + np.trace(np.linalg.solve(S_plus, scatter)))
        e_minus = -0.5 * (logdet0 + np.trace(scatter) / sigma2)
        scores[j] = (e_plus - e_minus) + digamma(a[j]) - digamma(b[j])
    return scores


def test_first_two_picks_match_brute_force():
    rng = np.random.default_rng(1)
    n, K = 40, 12
    D = rng.standard_normal((n, K))
    D /= np.linalg.norm(D, axis=0)
    gamma_w, sigma2 = 1.0, 0.04
    a = np.full(K, 2.0)
    b = np.full(K, 2.0)  # digamma difference = 0
    obs = rng.random(n) < 0.6
    x = 2.0 * D[:, 3] + 1.5 * D[:, 7] + 0.05 * rng.standard_normal(n)
    x_o, D_o = x[obs], D[obs]

    codes = sparse_code_batch(
        x[None, :], obs[None, :], D, a, b,
        gamma_w=gamma_w, sigma2=sigma2, max_atoms=2,
    )
    supp = codes.supports[0]
    assert supp.size == 2
    # Brute-force first pick (A empty).
    s0 = _brute_scores(x_o, D_o, [], None, None, a, b, gamma_w, sigma2)
    assert supp[0] == int(np.argmax(s0)) and s0.max() > 0
    # Brute-force second pick given q(c_A).
    A = [supp[0]]
    DA = D_o[:, A]
    Sigma_A = np.linalg.inv(gamma_w * np.eye(1) + DA.T @ DA / sigma2)
    mu_A = Sigma_A @ DA.T @ x_o / sigma2
    s1 = _brute_scores(x_o, D_o, A, mu_A, Sigma_A, a, b, gamma_w, sigma2)
    s1[A[0]] = -np.inf
    assert supp[1] == int(np.argmax(s1)) and s1.max() > 0
    # Posterior weights match the direct solve on the support.
    DA2 = D_o[:, supp]
    Sig2 = np.linalg.inv(gamma_w * np.eye(2) + DA2.T @ DA2 / sigma2)
    mu2 = Sig2 @ DA2.T @ x_o / sigma2
    np.testing.assert_allclose(codes.weights[0, supp], mu2, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(codes.covariances[0], Sig2, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(codes.predictions[0], D @ codes.weights[0])


def test_batch_results_match_single_patch_coding():
    """Regression: per-patch results must not depend on batch mates.

    Patches with a shorter support than the batch maximum were previously
    given final posteriors from a system padded with phantom copies of
    atom 0, corrupting their weights/covariances (thesis Sec. 3.2.2.1:
    each subregion's solution is an independent problem). Coded alone,
    the same patch gave the correct posterior.
    """
    # Adversarial case: atom 0 (the phantom pad) is strongly correlated
    # with the short patch's single atom, and support lengths differ.
    rng = np.random.default_rng(0)
    n, K = 30, 12
    D = rng.standard_normal((n, K))
    D /= np.linalg.norm(D, axis=0)
    D[:, 0] = D[:, 5] + 0.05 * rng.standard_normal(n)
    D[:, 0] /= np.linalg.norm(D[:, 0])
    a = b = np.full(K, 2.0)
    X = np.vstack([
        3.0 * D[:, 5],
        2.0 * D[:, 3] + 1.5 * D[:, 7] + 1.2 * D[:, 9] + 1.0 * D[:, 11],
    ])
    M = np.ones_like(X, dtype=bool)
    batched = sparse_code_batch(X, M, D, a, b, gamma_w=1.0, sigma2=0.04)

    # Direct solve for the short patch's posterior on its support.
    supp0 = batched.supports[0]
    assert supp0.size == 1 and batched.supports[1].size > 1  # mixed lengths
    Sig0 = np.linalg.inv(
        np.eye(supp0.size) + D[:, supp0].T @ D[:, supp0] / 0.04
    )
    mu0 = Sig0 @ D[:, supp0].T @ X[0] / 0.04
    np.testing.assert_allclose(batched.weights[0, supp0], mu0, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(batched.covariances[0], Sig0, rtol=1e-8, atol=1e-10)

    # Every patch: batched result == coding it alone (masked, random case).
    rng = np.random.default_rng(7)
    n2, K2, B2 = 20, 8, 6
    D2 = rng.standard_normal((n2, K2)) * 0.5
    X2 = rng.standard_normal((B2, n2))
    M2 = rng.random((B2, n2)) < 0.6
    a2, b2 = np.full(K2, 3.0), np.full(K2, 20.0)
    batched2 = sparse_code_batch(X2, M2, D2, a2, b2, gamma_w=0.7, sigma2=0.09)
    assert len({s.size for s in batched2.supports}) > 1  # mixed lengths
    for i in range(B2):
        single = sparse_code_batch(
            X2[i:i + 1], M2[i:i + 1], D2, a2, b2, gamma_w=0.7, sigma2=0.09
        )
        np.testing.assert_array_equal(batched2.supports[i], single.supports[0])
        np.testing.assert_allclose(
            batched2.weights[i], single.weights[0], rtol=1e-8, atol=1e-10
        )
        np.testing.assert_allclose(
            batched2.covariances[i], single.covariances[0], rtol=1e-8, atol=1e-10
        )
        np.testing.assert_allclose(
            batched2.predictions[i], single.predictions[0], rtol=1e-8, atol=1e-10
        )


def test_empty_patch_and_cap():
    rng = np.random.default_rng(2)
    D = rng.standard_normal((20, 8))
    a = b = np.full(8, 2.0)
    X = rng.standard_normal((3, 20))
    M = np.vstack([np.zeros(20, bool), np.ones(20, bool), np.ones(20, bool)])
    codes = sparse_code_batch(X, M, D, a, b, gamma_w=1.0, sigma2=0.01, max_atoms=3)
    assert codes.supports[0].size == 0
    assert np.all(codes.weights[0] == 0)
    assert all(s.size <= 3 for s in codes.supports)


def test_dictionary_proposal_full_mask_is_eq15():
    rng = np.random.default_rng(3)
    n, K, B = 24, 10, 16
    D = rng.standard_normal((n, K)) * 0.3
    X = rng.standard_normal((B, n)) * 3
    M = np.ones((B, n), bool)
    a = np.full(K, 3.0)
    b = np.full(K, 30.0)
    codes = sparse_code_batch(X, M, D, a, b, gamma_w=0.5, sigma2=0.05)
    prior_scale = 0.7
    prop = _dictionary_proposal(X, M, codes, prior_scale)
    num = X.T @ codes.weights
    Bmat = prior_scale * np.eye(K)
    for i in range(B):
        supp = codes.supports[i]
        if supp.size:
            Zi = np.diag(codes.z[i].astype(float))
            mu_full = codes.weights[i]
            block = np.outer(mu_full, mu_full)
            block[np.ix_(supp, supp)] += codes.covariances[i]
            Bmat += Zi @ block @ Zi
    expected = np.linalg.solve(Bmat.T, num.T).T
    np.testing.assert_allclose(prop, expected, rtol=1e-8, atol=1e-10)
