import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from coding_info_suite import (
    verify_theorem_21,
    verify_theorem_31,
    verify_theorem_41,
    verify_theorem_51,
)


def test_theorem_21_euler_hamming_ball_sandwich():
    res = verify_theorem_21()
    assert res["violations"] == 0
    row = [r for r in res["rows"] if r["q"] == 2 and r["n"] == 500 and r["t"] == 100][0]
    assert row["rel_width_pct"] < 0.1
    assert row["gv_gain_vs_entropy"] > 16.5


def test_theorem_31_discrete_johnson_plotkin():
    res = verify_theorem_31()
    assert res["cw_strictly_improved_count"] > 100
    assert res["plotkin_strictly_improved_count"] > 50


def test_theorem_41_polar_variance_and_lecam():
    res = verify_theorem_41()
    assert res["violations"] == 0
    assert res["max_id_err"] < 1e-13
    row = [r for r in res["bsc_rows"] if r["p"] == 0.01][0]
    assert row["arikan_over_lecam_Z"] > 1.28
    assert abs(res["bec_05"]["var_w"]) < 1e-14


def test_theorem_51_heavy_prefix_huffman():
    res = verify_theorem_51()
    assert res["violations"] == 0
    g45 = res["benchmarks"]["geom_045_m10"]
    assert abs(g45["R_ub"] - g45["R_lb"]) < 1e-14
    assert g45["gain_vs_gallager_half"] > 25.0
    m3 = res["benchmarks"]["mixed_3_plus_u9"]
    assert m3["gain_vs_gallager_half"] > 14.0
