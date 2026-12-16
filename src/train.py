import argparse
import json
import os
from datetime import datetime, timezone

import tensorflow as tf

from src.config import load_config
from src.data_pipeline import assign_split, build_dataset
from src.model import HedgeModel


def _discover_stocks(config):
    price_dir = os.path.join(config.data_dir, "price", "preprocessed")
    return sorted(name[:-4] for name in os.listdir(price_dir) if name.endswith(".txt"))


def _load_records(config, stocks):
    price_dir = os.path.join(config.data_dir, "price", "preprocessed")
    tweet_dir = os.path.join(config.data_dir, "tweet", "preprocessed")
    records = []
    for stock in stocks:
        with open(os.path.join(price_dir, f"{stock}.txt")) as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 6:
                    continue
                date, mv_pct = parts[0], float(parts[1])
                price = [float(p) for p in parts[3:6]]
                label = 0 if mv_pct <= 1e-7 else 1

                tweet_path = os.path.join(tweet_dir, stock, date)
                tweets = []
                if os.path.exists(tweet_path):
                    with open(tweet_path) as tweet_f:
                        for tweet_line in tweet_f:
                            tweets.append(json.loads(tweet_line)["text"])

                records.append({"stock": stock, "date": date, "tweets": tweets, "price": price, "label": label})
    return records


def main(config_path: str, n_stocks: int = None, n_epochs: int = None, checkpoint_root: str = "checkpoints") -> str:
    config = load_config(config_path)

    stocks = _discover_stocks(config)
    if n_stocks is not None:
        stocks = stocks[:n_stocks]
    records = _load_records(config, stocks)

    train_records = [r for r in records if assign_split(r["date"], config) == "train"]
    dev_records = [r for r in records if assign_split(r["date"], config) == "dev"]
    train_ds = build_dataset(config, "train", train_records)
    dev_ds = build_dataset(config, "dev", dev_records)

    model = HedgeModel(config)
    model.compile(optimizer=tf.keras.optimizers.Adam(0.001))
    model.fit(train_ds, validation_data=dev_ds, epochs=n_epochs or config.n_epochs, shuffle=False)

    for sample_batch in train_ds.take(1):
        model(sample_batch)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    checkpoint_dir = os.path.join(checkpoint_root, timestamp)
    os.makedirs(checkpoint_dir, exist_ok=True)
    model.save_weights(os.path.join(checkpoint_dir, "model.weights.h5"))
    return checkpoint_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--n-stocks", type=int, default=None)
    parser.add_argument("--n-epochs", type=int, default=None)
    args = parser.parse_args()
    print(main(args.config, n_stocks=args.n_stocks, n_epochs=args.n_epochs))
