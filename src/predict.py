import os

import tensorflow as tf

from src.config import Config
from src.data_pipeline import build_predict_window, load_vocab
from src.model import HedgeModel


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
