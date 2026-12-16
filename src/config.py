import os
from dataclasses import dataclass, fields

import yaml


@dataclass
class Config:
    max_n_days: int
    max_n_msgs: int
    max_n_words: int
    word_embed_size: int
    stock_embed_size: int
    mel_h_size: int
    h_size: int
    g_size: int
    y_size: int
    batch_size: int
    n_epochs: int
    alpha: float
    kl_lambda_anneal_rate: float
    kl_lambda_start_step: int
    constant_kl_lambda: float
    train_start_date: str
    train_end_date: str
    dev_start_date: str
    dev_end_date: str
    test_start_date: str
    test_end_date: str
    data_dir: str
    glove_path: str
    vocab_path: str


def _resolve_paths(raw_paths: dict) -> dict:
    if "data_dir" in raw_paths:
        return {
            "data_dir": raw_paths["data_dir"],
            "glove_path": raw_paths["glove_path"],
            "vocab_path": raw_paths["vocab_path"],
        }
    return {
        "data_dir": raw_paths["data"],
        "glove_path": os.path.join(raw_paths["res"], raw_paths["glove"]),
        "vocab_path": os.path.join(raw_paths["res"], raw_paths["vocab_tweet"]),
    }


def load_config(path: str) -> Config:
    with open(path) as f:
        raw = yaml.safe_load(f)
    known_fields = {f.name for f in fields(Config)}
    model_kwargs = {k: v for k, v in raw["model"].items() if k in known_fields}
    return Config(**model_kwargs, **raw["dates"], **_resolve_paths(raw["paths"]))
