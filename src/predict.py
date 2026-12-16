import argparse
import os

import tensorflow as tf

from src.config import Config, load_config
from src.data_pipeline import build_predict_window, load_vocab
from src.model import HedgeModel
from src.train import _discover_stocks, _load_records


class InsufficientHistoryError(Exception):
    pass


def predict_movement(stock: str, date: str, checkpoint_dir: str, config: Config, data: list) -> dict:
    history = sorted(
        (r for r in data if r["stock"] == stock and r["date"] < date),
        key=lambda r: r["date"],
    )
    if len(history) < config.max_n_days:
        raise InsufficientHistoryError(
            f"need {config.max_n_days} trailing days of history for {stock} before {date}, got {len(history)}"
        )
    window = history[-config.max_n_days :]

    batch = build_predict_window(config, window)

    vocab_size = len(load_vocab(config.vocab_path))
    model = HedgeModel(config, vocab_size=vocab_size)
    model(batch)
    model.load_weights(os.path.join(checkpoint_dir, "model.weights.h5"))
    y_logits = model(batch)

    probs = tf.nn.softmax(y_logits)[0]
    pred_idx = int(tf.argmax(probs))
    return {
        "stock": stock,
        "date": date,
        "prediction": "up" if pred_idx == 1 else "down",
        "confidence": float(probs[pred_idx]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--stock", required=True)
    parser.add_argument("--date", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    records = _load_records(config, _discover_stocks(config))
    print(predict_movement(args.stock, args.date, args.checkpoint_dir, config, records))


if __name__ == "__main__":
    main()
