import re

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
PREDICTION_TO_IS_UP = {"up": True, "down": False}


def record_prediction(stock: str, date: str, prediction: str, w3, contract_address: str, abi: list, account: str) -> dict:
    if prediction not in PREDICTION_TO_IS_UP:
        raise ValueError(f"prediction must be 'up' or 'down', got {prediction!r}")
    if not DATE_RE.match(date):
        raise ValueError(f"date must match YYYY-MM-DD, got {date!r}")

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
