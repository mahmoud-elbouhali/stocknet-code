from unittest.mock import Mock

import pytest

from src.blockchain_client import record_prediction


def test_record_prediction_rejects_invalid_prediction_value():
    mock_w3 = Mock()
    with pytest.raises(ValueError):
        record_prediction("AAPL", "2016-01-04", "sideways", mock_w3, "0x0", [], "0x0")
    mock_w3.eth.contract.assert_not_called()


def test_record_prediction_rejects_invalid_date_format():
    mock_w3 = Mock()
    with pytest.raises(ValueError):
        record_prediction("AAPL", "01-04-2016", "up", mock_w3, "0x0", [], "0x0")
    mock_w3.eth.contract.assert_not_called()


def test_record_prediction_round_trip(local_hardhat_node, deployed_registry):
    w3, contract_address, abi, account = deployed_registry
    result = record_prediction("AAPL", "2016-01-04", "up", w3, contract_address, abi, account)
    receipt = w3.eth.get_transaction_receipt(result["tx_hash"])
    assert receipt.status == 1
