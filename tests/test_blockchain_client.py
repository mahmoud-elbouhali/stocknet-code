from unittest.mock import Mock

import pytest

from src.blockchain_client import get_prediction, record_prediction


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


def test_record_prediction_rejects_date_with_trailing_newline():
    mock_w3 = Mock()
    with pytest.raises(ValueError):
        record_prediction("AAPL", "2016-01-04\n", "up", mock_w3, "0x0", [], "0x0")
    mock_w3.eth.contract.assert_not_called()


def test_record_prediction_rejects_fullwidth_unicode_digits_in_date():
    mock_w3 = Mock()
    with pytest.raises(ValueError):
        record_prediction("AAPL", "２０１６-０１-０４", "up", mock_w3, "0x0", [], "0x0")
    mock_w3.eth.contract.assert_not_called()


def test_record_prediction_rejects_invalid_calendar_date():
    mock_w3 = Mock()
    with pytest.raises(ValueError):
        record_prediction("AAPL", "2016-13-45", "up", mock_w3, "0x0", [], "0x0")
    mock_w3.eth.contract.assert_not_called()


def test_record_prediction_rejects_empty_stock():
    mock_w3 = Mock()
    with pytest.raises(ValueError):
        record_prediction("", "2016-01-04", "up", mock_w3, "0x0", [], "0x0")
    mock_w3.eth.contract.assert_not_called()


def test_record_prediction_rejects_stock_with_invalid_characters():
    mock_w3 = Mock()
    with pytest.raises(ValueError):
        record_prediction("AA PL;", "2016-01-04", "up", mock_w3, "0x0", [], "0x0")
    mock_w3.eth.contract.assert_not_called()


def test_record_prediction_round_trip(local_hardhat_node, deployed_registry):
    w3, contract_address, abi, account = deployed_registry
    result = record_prediction("AAPL", "2016-01-04", "up", w3, contract_address, abi, account)
    receipt = w3.eth.get_transaction_receipt(result["tx_hash"])
    assert receipt.status == 1


def test_get_prediction_returns_none_when_not_recorded(local_hardhat_node, deployed_registry):
    w3, contract_address, abi, _ = deployed_registry
    assert get_prediction("AAPL", "2099-01-01", w3, contract_address, abi) is None


def test_get_prediction_returns_recorded_value(local_hardhat_node, deployed_registry):
    w3, contract_address, abi, account = deployed_registry
    record_prediction("AAPL", "2016-01-04", "up", w3, contract_address, abi, account)
    result = get_prediction("AAPL", "2016-01-04", w3, contract_address, abi)
    assert result == {"stock": "AAPL", "date": "2016-01-04", "prediction": "up", "timestamp": result["timestamp"]}
