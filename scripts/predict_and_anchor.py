import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from web3 import Web3  # noqa: E402

from src.config import load_config  # noqa: E402
from src.predict import predict_movement  # noqa: E402
from src.blockchain_client import record_prediction  # noqa: E402
from src.train import _discover_stocks, _load_records  # noqa: E402


def predict_and_anchor(stock, date, checkpoint_dir, config, records, w3, contract_address, abi, account) -> dict:
    """Predict stock's movement for date from checkpoint_dir, then record the
    prediction on-chain. Returns predict_movement's result merged with
    record_prediction's tx receipt info."""
    result = predict_movement(stock, date, checkpoint_dir, config, records)
    anchor = record_prediction(stock, date, result["prediction"], w3, contract_address, abi, account)
    return {**result, **anchor}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stock", required=True)
    parser.add_argument("--date", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--deployed-address", default="deployed_address.json")
    parser.add_argument("--rpc-url", default="http://127.0.0.1:8545")
    args = parser.parse_args()

    config = load_config(args.config)
    stocks = _discover_stocks(config)
    records = _load_records(config, stocks)

    with open(args.deployed_address) as f:
        deployed = json.load(f)
    w3 = Web3(Web3.HTTPProvider(args.rpc_url))
    account = w3.eth.accounts[0]

    result = predict_and_anchor(
        args.stock,
        args.date,
        args.checkpoint_dir,
        config,
        records,
        w3,
        deployed["address"],
        deployed["abi"],
        account,
    )
    print(result)


if __name__ == "__main__":
    main()
