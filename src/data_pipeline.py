import json

import numpy as np
import tensorflow as tf

from src.config import Config

UNK = "<unk>"


def load_vocab(vocab_path: str) -> dict:
    with open(vocab_path) as f:
        words = json.load(f)
    vocab = {UNK: 0}
    for word in words:
        vocab.setdefault(word, len(vocab))
    return vocab


def tokens_to_ids(tokens, vocab: dict) -> list:
    unk = vocab[UNK]
    return [vocab.get(token, unk) for token in tokens]


def assign_split(date: str, config: Config):
    if config.train_start_date <= date < config.train_end_date:
        return "train"
    if config.dev_start_date <= date < config.dev_end_date:
        return "dev"
    if config.test_start_date <= date < config.test_end_date:
        return "test"
    return None


def _pad_messages(tweets, vocab: dict, max_n_msgs: int, max_n_words: int):
    word_ids = np.zeros((max_n_msgs, max_n_words), dtype=np.int32)
    for m, tokens in enumerate(tweets[:max_n_msgs]):
        ids = tokens_to_ids(tokens, vocab)[:max_n_words]
        word_ids[m, : len(ids)] = ids
    return word_ids, min(len(tweets), max_n_msgs)


def _windows_for_stock(records, max_n_days: int):
    for i in range(max_n_days - 1, len(records)):
        yield records[i - max_n_days + 1 : i + 1]


def build_dataset(config: Config, split: str, data: list) -> tf.data.Dataset:
    vocab = load_vocab(config.vocab_path)
    by_stock = {}
    for record in sorted(data, key=lambda r: r["date"]):
        by_stock.setdefault(record["stock"], []).append(record)

    def generator():
        for records in by_stock.values():
            for window in _windows_for_stock(records, config.max_n_days):
                word_ids = np.zeros((config.max_n_days, config.max_n_msgs, config.max_n_words), dtype=np.int32)
                n_msgs = np.zeros((config.max_n_days,), dtype=np.int32)
                price = np.zeros((config.max_n_days, 3), dtype=np.float32)
                for d, day in enumerate(window):
                    word_ids[d], n_msgs[d] = _pad_messages(day["tweets"], vocab, config.max_n_msgs, config.max_n_words)
                    price[d] = day["price"]
                yield {
                    "word_ids": word_ids,
                    "n_msgs": n_msgs,
                    "price": price,
                    "label": np.int32(window[-1]["label"]),
                }

    output_signature = {
        "word_ids": tf.TensorSpec(shape=(config.max_n_days, config.max_n_msgs, config.max_n_words), dtype=tf.int32),
        "n_msgs": tf.TensorSpec(shape=(config.max_n_days,), dtype=tf.int32),
        "price": tf.TensorSpec(shape=(config.max_n_days, 3), dtype=tf.float32),
        "label": tf.TensorSpec(shape=(), dtype=tf.int32),
    }
    return tf.data.Dataset.from_generator(generator, output_signature=output_signature).batch(config.batch_size)
