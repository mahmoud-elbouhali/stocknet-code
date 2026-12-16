import re
from datetime import datetime

DATE_RE = re.compile(r"\A\d{4}-\d{2}-\d{2}\Z", re.ASCII)
STOCK_RE = re.compile(r"\A[A-Za-z0-9.\-]{1,10}\Z", re.ASCII)
PREDICTION_TO_IS_UP = {"up": True, "down": False}


def record_prediction(stock: str, date: str, prediction: str, w3, contract_address: str, abi: list, account: str) -> dict:
    if prediction not in PREDICTION_TO_IS_UP:
        raise ValueError(f"prediction must be 'up' or 'down', got {prediction!r}")
    if not DATE_RE.match(date):
        raise ValueError(f"date must match YYYY-MM-DD, got {date!r}")
    try:
        datetime.strptime(date, "%Y-%m-%d")
    except ValueError:
        raise ValueError(f"date is not a valid calendar date, got {date!r}")
    if not STOCK_RE.match(stock):
        raise ValueError(f"stock must be 1-10 characters of letters, digits, '.' or '-', got {stock!r}")

    contract = w3.eth.contract(address=contract_address, abi=abi)
    tx_hash = contract.functions.recordPrediction(stock, date, PREDICTION_TO_IS_UP[prediction]).transact(
        {"from": account}
    )
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash)
    return {"tx_hash": tx_hash.hex(), "block_number": receipt.blockNumber}


def get_prediction(stock: str, date: str, w3, contract_address: str, abi: list):
    contract = w3.eth.contract(address=contract_address, abi=abi)
    exists, is_up, timestamp = contract.functions.getPrediction(stock, date).call()
    if not exists:
        return None
    return {
        "stock": stock,
        "date": date,
        "prediction": "up" if is_up else "down",
        "timestamp": timestamp,
    }
