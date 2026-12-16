import tensorflow as tf
import pytest

from src.config import Config
from src.model import HedgeModel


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


@pytest.fixture
def toy_batch(toy_config):
    batch_size = 4
    return {
        "word_ids": tf.random.uniform(
            (batch_size, toy_config.max_n_days, toy_config.max_n_msgs, toy_config.max_n_words),
            maxval=100,
            dtype=tf.int32,
        ),
        "n_msgs": tf.random.uniform(
            (batch_size, toy_config.max_n_days), maxval=toy_config.max_n_msgs, dtype=tf.int32
        ),
        "price": tf.random.normal((batch_size, toy_config.max_n_days, 3)),
        "label": tf.random.uniform((batch_size,), maxval=2, dtype=tf.int32),
    }


@pytest.fixture
def toy_checkpoint(tmp_path, toy_config, toy_batch):
    model = HedgeModel(toy_config)
    model(toy_batch)
    checkpoint_dir = tmp_path / "checkpoint"
    checkpoint_dir.mkdir()
    model.save_weights(str(checkpoint_dir / "model.weights.h5"))
    return str(checkpoint_dir)
