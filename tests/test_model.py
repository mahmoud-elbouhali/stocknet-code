import numpy as np
import tensorflow as tf

from src.model import HedgeModel


def test_train_step_returns_finite_loss(toy_config, toy_batch):
    model = HedgeModel(toy_config)
    model.compile(optimizer=tf.keras.optimizers.Adam(0.001))
    metrics = model.train_step(toy_batch)
    assert tf.math.is_finite(metrics["loss"])


def test_model_threads_vocab_size_and_embedding_weights_into_the_encoder(toy_config):
    vocab_size, word_embed_size = 6, toy_config.word_embed_size
    embedding_weights = np.zeros((vocab_size, word_embed_size), dtype=np.float32)
    embedding_weights[3] = 1.0
    batch = {
        "word_ids": tf.zeros((1, toy_config.max_n_days, 1, 1), dtype=tf.int32),
        "n_msgs": tf.zeros((1, toy_config.max_n_days), dtype=tf.int32),
        "price": tf.zeros((1, toy_config.max_n_days, 3), dtype=tf.float32),
    }

    model = HedgeModel(toy_config, vocab_size=vocab_size, embedding_weights=embedding_weights)
    model(batch)

    assert model.mie.embedding.input_dim == vocab_size
    np.testing.assert_allclose(model.mie.embedding.get_weights()[0], embedding_weights)


def test_loss_decreases_over_repeated_steps_on_one_batch(toy_config, toy_batch):
    model = HedgeModel(toy_config)
    model.compile(optimizer=tf.keras.optimizers.Adam(0.01))
    first_loss = model.train_step(toy_batch)["loss"].numpy()
    for _ in range(4):
        last_loss = model.train_step(toy_batch)["loss"].numpy()
    assert last_loss < first_loss
