import tensorflow as tf

from src.model import HedgeModel


def test_train_step_returns_finite_loss(toy_config, toy_batch):
    model = HedgeModel(toy_config)
    model.compile(optimizer=tf.keras.optimizers.Adam(0.001))
    metrics = model.train_step(toy_batch)
    assert tf.math.is_finite(metrics["loss"])


def test_loss_decreases_over_repeated_steps_on_one_batch(toy_config, toy_batch):
    model = HedgeModel(toy_config)
    model.compile(optimizer=tf.keras.optimizers.Adam(0.01))
    first_loss = model.train_step(toy_batch)["loss"].numpy()
    for _ in range(4):
        last_loss = model.train_step(toy_batch)["loss"].numpy()
    assert last_loss < first_loss
