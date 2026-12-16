import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from web3 import Web3

from src.blockchain_client import get_prediction

DEPLOYED_ADDRESS_PATH = os.path.join(os.path.dirname(__file__), "..", "deployed_address.json")


def main(stock: str, date: str) -> None:
    with open(DEPLOYED_ADDRESS_PATH) as f:
        deployed = json.load(f)

    w3 = Web3(Web3.HTTPProvider("http://127.0.0.1:8545"))
    result = get_prediction(stock, date, w3, deployed["address"], deployed["abi"])

    if result is None:
        print(f"Aucune prédiction enregistrée pour {stock} / {date}.")
        return

    print(
        f"{result['stock']} / {result['date']} : {result['prediction']} "
        f"(horodatage bloc : {result['timestamp']})"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stock", required=True)
    parser.add_argument("--date", required=True)
    args = parser.parse_args()
    main(args.stock, args.date)
