import pytest

from src.config import Config


@pytest.fixture
def toy_config():
    return Config(
        max_n_days=5,
        max_n_msgs=30,
        max_n_words=40,
        word_embed_size=50,
        stock_embed_size=150,
        mel_h_size=100,
        h_size=150,
        g_size=50,
        y_size=2,
        batch_size=32,
        n_epochs=15,
        alpha=0.5,
        kl_lambda_anneal_rate=0.005,
        kl_lambda_start_step=0,
        constant_kl_lambda=0.1,
        train_start_date="2014-01-01",
        train_end_date="2015-08-01",
        dev_start_date="2015-08-01",
        dev_end_date="2015-10-01",
        test_start_date="2015-10-01",
        test_end_date="2016-01-01",
        data_dir="data/",
        glove_path="res/glove.twitter.27B.50d.txt",
        vocab_path="res/vocab.txt",
    )
