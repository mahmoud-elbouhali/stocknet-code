import tensorflow as tf

from src.config import Config
from src.layers import MarketInfoEncoder, TemporalAttention, VariationalMovementDecoder, kl_lambda


class HedgeModel(tf.keras.Model):
    def __init__(self, config: Config, vocab_size: int = 30000, embedding_weights=None, **kwargs):
        super().__init__(**kwargs)
        self.config = config
        self.mie = MarketInfoEncoder(
            word_embed_size=config.word_embed_size,
            stock_embed_size=config.stock_embed_size,
            mel_h_size=config.mel_h_size,
            vocab_size=vocab_size,
            embedding_weights=embedding_weights,
        )
        self.vmd = VariationalMovementDecoder(h_size=config.h_size, g_size=config.g_size, y_size=config.y_size)
        self.ata = TemporalAttention()
        self._step = tf.Variable(0, trainable=False, dtype=tf.int64)

    def build(self, input_shape):
        super().build(input_shape)

    def call(self, inputs, training=False):
        day_vectors = self.mie(inputs["word_ids"], inputs["price"], inputs["n_msgs"])
        y_logits, _ = self.vmd(day_vectors, training=training)
        return y_logits

    def train_step(self, data):
        with tf.GradientTape() as tape:
            day_vectors = self.mie(data["word_ids"], data["price"], data["n_msgs"])
            y_logits, kl_loss = self.vmd(day_vectors, training=True)
            aux_loss = self.ata(day_vectors)
            classification_loss = tf.reduce_mean(
                tf.keras.losses.sparse_categorical_crossentropy(data["label"], y_logits, from_logits=True)
            )
            lam = kl_lambda(self._step, self.config.kl_lambda_start_step, self.config.kl_lambda_anneal_rate)
            loss = classification_loss + lam * kl_loss + self.config.alpha * aux_loss

        grads = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        self._step.assign_add(1)
        return {"loss": loss, "classification_loss": classification_loss, "kl_loss": kl_loss, "aux_loss": aux_loss}

    def test_step(self, data):
        day_vectors = self.mie(data["word_ids"], data["price"], data["n_msgs"])
        y_logits, kl_loss = self.vmd(day_vectors, training=False)
        aux_loss = self.ata(day_vectors)
        classification_loss = tf.reduce_mean(
            tf.keras.losses.sparse_categorical_crossentropy(data["label"], y_logits, from_logits=True)
        )
        loss = classification_loss + self.config.constant_kl_lambda * kl_loss + self.config.alpha * aux_loss
        return {"loss": loss, "classification_loss": classification_loss, "kl_loss": kl_loss, "aux_loss": aux_loss}
