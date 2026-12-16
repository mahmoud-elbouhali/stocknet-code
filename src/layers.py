import tensorflow as tf


def kl_lambda(step, start_step: int = 0, anneal_rate: float = 0.005):
    step = tf.cast(step, tf.float32)
    start_step = tf.cast(start_step, tf.float32)
    raw = tf.sigmoid(anneal_rate * (step - start_step))
    return tf.maximum(0.0, (raw - 0.5) * 2.0)


class MarketInfoEncoder(tf.keras.layers.Layer):
    def __init__(
        self,
        word_embed_size=50,
        stock_embed_size=150,
        mel_h_size=100,
        vocab_size=30000,
        embedding_weights=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        embeddings_initializer = "uniform"
        if embedding_weights is not None:
            embeddings_initializer = tf.keras.initializers.Constant(embedding_weights)
        self.embedding = tf.keras.layers.Embedding(
            vocab_size, word_embed_size, embeddings_initializer=embeddings_initializer
        )
        self.word_gru = tf.keras.layers.GRU(word_embed_size)
        self.msg_to_stock = tf.keras.layers.Dense(stock_embed_size, activation="tanh")
        self.day_gru = tf.keras.layers.GRU(mel_h_size, return_sequences=True)

    def call(self, word_ids, price, n_msgs):
        batch, days, msgs, words = (
            tf.shape(word_ids)[0],
            tf.shape(word_ids)[1],
            tf.shape(word_ids)[2],
            tf.shape(word_ids)[3],
        )
        flat_words = tf.reshape(word_ids, (batch * days * msgs, words))
        embedded = self.embedding(flat_words)
        msg_vectors = self.word_gru(embedded)
        msg_vectors = tf.reshape(msg_vectors, (batch, days, msgs, -1))

        mask = tf.sequence_mask(n_msgs, maxlen=msgs, dtype=tf.float32)
        mask = tf.expand_dims(mask, axis=-1)
        msg_sum = tf.reduce_sum(msg_vectors * mask, axis=2)
        msg_count = tf.maximum(tf.reduce_sum(mask, axis=2), 1.0)
        day_message_vec = msg_sum / msg_count

        stock_vec = self.msg_to_stock(day_message_vec)
        combined = tf.concat([stock_vec, price], axis=-1)
        return self.day_gru(combined)


class VariationalMovementDecoder(tf.keras.layers.Layer):
    def __init__(self, h_size=150, g_size=50, y_size=2, **kwargs):
        super().__init__(**kwargs)
        self.rec_gru = tf.keras.layers.GRU(h_size, return_sequences=True)
        self.mean_dense = tf.keras.layers.Dense(g_size)
        self.logvar_dense = tf.keras.layers.Dense(g_size)
        self.out_dense = tf.keras.layers.Dense(y_size)

    def call(self, day_vectors, training=False):
        hidden_states = self.rec_gru(day_vectors)
        mean = self.mean_dense(hidden_states)
        logvar = self.logvar_dense(hidden_states)
        if training:
            eps = tf.random.normal(tf.shape(mean))
            z = mean + tf.exp(0.5 * logvar) * eps
        else:
            z = mean
        kl_per_step = -0.5 * tf.reduce_sum(1.0 + logvar - tf.square(mean) - tf.exp(logvar), axis=-1)
        kl_loss = tf.reduce_mean(tf.reduce_sum(kl_per_step, axis=1))
        y_logits = self.out_dense(z[:, -1, :])
        return y_logits, kl_loss


class TemporalAttention(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.score_dense = tf.keras.layers.Dense(1)

    def call(self, hidden_states):
        scores = tf.squeeze(self.score_dense(hidden_states), axis=-1)
        weights = tf.nn.softmax(scores, axis=-1)
        context = tf.reduce_sum(hidden_states * tf.expand_dims(weights, axis=-1), axis=1, keepdims=True)
        return tf.reduce_mean(tf.square(hidden_states - context))
