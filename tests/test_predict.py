import pytest

from src.predict import InsufficientHistoryError, predict_movement


@pytest.fixture
def five_days_of_aapl():
    dates = ["2016-01-03", "2016-01-04", "2016-01-05", "2016-01-06", "2016-01-07"]
    return [
        {"stock": "AAPL", "date": date, "tweets": [["buy"]], "price": [0.1, 0.0, 0.0], "label": 1}
        for date in dates
    ]


def test_predict_movement_raises_on_insufficient_history(toy_config, toy_checkpoint):
    with pytest.raises(InsufficientHistoryError):
        predict_movement("AAPL", "2014-01-02", toy_checkpoint, toy_config, data=[])


def test_predict_movement_returns_up_or_down(toy_config, toy_checkpoint, five_days_of_aapl):
    result = predict_movement("AAPL", "2016-01-08", toy_checkpoint, toy_config, five_days_of_aapl)
    assert result["stock"] == "AAPL"
    assert result["date"] == "2016-01-08"
    assert result["prediction"] in ("up", "down")
    assert 0.0 <= result["confidence"] <= 1.0
