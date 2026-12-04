"""Unit tests for emotion_decomp (prompts, parsing, leak checks, PCA/OMP/Mahalanobis math, split orthogonality)."""
import numpy as np
from emotion_decomp import prompts as P
from emotion_decomp import gen_basis as GB
from emotion_decomp import analyze as AN


def test_prompts_integrity():
    assert len(P.EMOTIONS_171) == 171
    assert len(set(P.EMOTIONS_171)) == 171
    flat = [e for v in P.CLUSTERS_10.values() for e in v]
    assert set(flat) == set(P.EMOTIONS_171)
    assert len(P.IMPLICIT_VAL_12) == 12
    for emo, _ in P.IMPLICIT_VAL_12:
        assert emo in P.EMOTIONS_171
    for sw in P.NUMERICAL_SWEEPS_6:
        assert sw["expected_pos"] in P.EMOTIONS_171
        assert sw["expected_neg"] in P.EMOTIONS_171
    assert sum(len(v) for v in P.CONTROL_CONCEPTS_36.values()) == 36
    jobs = GB.build_jobs()
    assert len(jobs) == 171 * 15 + 36 * 10 + 50 + 8 * 14 * 2
    print("test_prompts_integrity OK")


def test_parsing_and_leaks():
    txt = "[story 1]\n" + "A " * 50 + "she paced the room.\n\n[story 2]\n" + "B " * 50 + "he stared at the floor."
    blks = GB.parse_numbered_blocks(txt, "story")
    assert len(blks) == 2
    assert GB.contains_leak("He felt desperate about the deadline.", "desperate")
    assert GB.contains_leak("Her desperation grew.", "desperate")
    assert not GB.contains_leak("He paced the hallway, refreshing the page.", "desperate")
    dtxt = "Scenario: Alex feels angry.\n\nAlex: Everything is fine.\n\nJordan: Really?\n\nAlex: Yes, totally fine."
    scen, turns = GB.parse_deflection(dtxt, "Alex", "Jordan")
    assert "Scenario:" in scen and len(turns) == 3 and turns[0][0] == "Alex"
    print("test_parsing_and_leaks OK")


def test_math_decomposition_and_split():
    rng = np.random.default_rng(0)
    d = 128
    # Create synthetic low-rank emotion subspace of dim 5
    E_true = np.linalg.qr(rng.standard_normal((d, 5)))[0].T  # [5, d]
    # Build 20 noisy emotions living mostly in E_true
    coefs = rng.standard_normal((20, 5))
    E_mat = coefs @ E_true + 0.05 * rng.standard_normal((20, d))
    names = [f"e{i}" for i in range(20)]

    # Vector v = 0.8 * E_true[0] + 0.6 * orthogonal
    orth = rng.standard_normal(d)
    orth -= E_true.T @ (E_true @ orth)
    orth /= np.linalg.norm(orth)
    v = 0.8 * E_true[0] + 0.6 * orth

    Q90, _ = AN.orthonormal_basis_pca(E_mat, var_frac=0.90)
    r2 = AN.subspace_r2(v, Q90)
    assert abs(r2 - 0.64) < 0.05, f"expected ~0.64, got {r2}"

    omp = AN.omp_curve(v, E_mat, names, ks=(1, 3, 5))
    assert omp["r2_by_k"]["5"] > 0.60

    # Test orthogonal split A = A_par + A_perp
    par = Q90.T @ (Q90 @ v)
    perp = v - par
    assert abs(float(par @ perp)) < 1e-10
    assert abs(np.linalg.norm(par) ** 2 + np.linalg.norm(perp) ** 2 - 1.0) < 1e-10
    print("test_math_decomposition_and_split OK")


if __name__ == "__main__":
    test_prompts_integrity()
    test_parsing_and_leaks()
    test_math_decomposition_and_split()
    print("ALL_TESTS_OK")
