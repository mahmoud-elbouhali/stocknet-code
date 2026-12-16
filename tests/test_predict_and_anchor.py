import pytest

from scripts.predict_and_anchor import predict_and_anchor
from src.blockchain_client import get_prediction


@pytest.fixture
def five_days_of_aapl():
    dates = ["2016-01-03", "2016-01-04", "2016-01-05", "2016-01-06", "2016-01-07"]
    return [
        {"stock": "AAPL", "date": date, "tweets": [["buy"]], "price": [0.1, 0.0, 0.0], "label": 1}
        for date in dates
    ]


def test_predict_and_anchor_records_the_prediction_on_chain(
    toy_config, toy_checkpoint, five_days_of_aapl, local_hardhat_node, deployed_registry
):
    w3, contract_address, abi, account = deployed_registry

    result = predict_and_anchor(
        "AAPL", "2016-01-08", toy_checkpoint, toy_config, five_days_of_aapl, w3, contract_address, abi, account
    )

    assert result["prediction"] in ("up", "down")
    assert "tx_hash" in result

    anchored = get_prediction("AAPL", "2016-01-08", w3, contract_address, abi)
    assert anchored["prediction"] == result["prediction"]
