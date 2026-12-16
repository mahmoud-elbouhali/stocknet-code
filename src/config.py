from dataclasses import dataclass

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


def load_config(path: str) -> Config:
    with open(path) as f:
        raw = yaml.safe_load(f)
    return Config(**raw["model"], **raw["dates"], **raw["paths"])
