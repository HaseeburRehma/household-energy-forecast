import numpy as np

import analysis as A
from more_models import aci


def test_aci_with_no_step_is_the_fixed_scaled_range():
    rng = np.random.default_rng(0)
    scores = rng.normal(0, 0.2, 300)
    pred = rng.uniform(15, 35, 50)
    actual = pred * (1 + rng.normal(0, 0.25, 50))
    lo, hi, _ = aci(pred, actual, scores, gamma=0.0)
    flo, fhi = A.band("scaled", pred, A.calibrate("scaled", scores + 1, np.ones(300)))
    assert np.allclose(lo, flo) and np.allclose(hi, fhi)


def test_aci_widens_after_misses_and_ignores_missing_days():
    scores = np.linspace(-0.3, 0.3, 201)
    pred = np.full(6, 20.0)
    actual = np.array([100.0, 100.0, np.nan, 20.0, 20.0, 20.0])  # two misses, one missing day, three hits
    lo, hi, alphas = aci(pred, actual, scores, gamma=0.05)
    assert alphas[1] < alphas[0] and alphas[2] < alphas[1]  # misses lower alpha, so the range widens
    assert alphas[3] == alphas[2]  # a day without an actual changes nothing
    assert hi[2] - lo[2] > hi[0] - lo[0]
    assert alphas[5] > alphas[4]  # hits narrow it again
