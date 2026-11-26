"""Coupling-aware MEF: hour classification from observed day-ahead prices."""
import numpy as np
import pandas as pd

from experiments.phase3_coupling_aware_mef import combine, regime


def test_regime_separated_full_partial_and_nan():
    p = pd.DataFrame({"BE": [100.0, 100.0, 100.0, np.nan], "FR": [120.0, 100.4, 100.0, 1.0],
                      "NL": [90.0, 100.0, 130.0, 1.0], "DE_LU": [80.0, 99.6, 100.0, 1.0]})
    r = regime(p, 0.5)
    assert r.iloc[:3].tolist() == ["separated", "full", "partial"]
    assert pd.isna(r.iloc[3])
    assert regime(p, 0.01).iloc[1] == "partial"          # 0.4 apart: not equal at 1 cent


def test_combine_uses_option_a_only_where_separated_or_partial_rule():
    df = pd.DataFrame({"regime_1.0": ["separated", "full", "partial"], "a": [1.0, 2.0, 3.0], "p": [10.0, 20.0, 30.0]})
    assert combine(df, 1.0, "pypsa", "a", "p").tolist() == [1.0, 20.0, 30.0]
    assert combine(df, 1.0, "option_a", "a", "p").tolist() == [1.0, 20.0, 3.0]
