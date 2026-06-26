"""load_stored_prediction — lecture DuckDB."""

from pollux_data import StoredMatchPrediction, load_stored_prediction


def test_load_stored_prediction_missing():
    assert load_stored_prediction("__no_such_match__") is None


def test_stored_prediction_dataclass():
    p = StoredMatchPrediction(
        match_id="x",
        prob_home=0.5,
        prob_draw=0.3,
        prob_away=0.2,
        lambda_home=1.5,
        lambda_away=1.0,
    )
    assert p.prob_home == 0.5
