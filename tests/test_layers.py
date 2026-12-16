import numpy as np
import tensorflow as tf

from src.layers import MarketInfoEncoder, TemporalAttention, VariationalMovementDecoder, kl_lambda


def test_market_info_encoder_output_shape():
    mie = MarketInfoEncoder(word_embed_size=50, stock_embed_size=150, mel_h_size=100)
    word_ids = tf.zeros((4, 5, 30, 40), dtype=tf.int32)
    price = tf.zeros((4, 5, 3), dtype=tf.float32)
    n_msgs = tf.zeros((4, 5), dtype=tf.int32)
    day_vectors = mie(word_ids, price, n_msgs)
    assert day_vectors.shape == (4, 5, 100)


def test_market_info_encoder_initializes_embedding_from_pretrained_weights():
    vocab_size, word_embed_size = 5, 4
    embedding_weights = np.arange(vocab_size * word_embed_size, dtype=np.float32).reshape(
        vocab_size, word_embed_size
    )
    mie = MarketInfoEncoder(
        word_embed_size=word_embed_size,
        stock_embed_size=8,
        mel_h_size=8,
        vocab_size=vocab_size,
        embedding_weights=embedding_weights,
    )
    word_ids = tf.zeros((1, 1, 1, 1), dtype=tf.int32)
    price = tf.zeros((1, 1, 3), dtype=tf.float32)
    n_msgs = tf.zeros((1, 1), dtype=tf.int32)
    mie(word_ids, price, n_msgs)

    np.testing.assert_allclose(mie.embedding.get_weights()[0], embedding_weights)


def test_variational_movement_decoder_returns_logits_and_positive_kl():
    vmd = VariationalMovementDecoder(h_size=150, g_size=50, y_size=2)
    day_vectors = tf.random.normal((4, 5, 100))
    y_logits, kl_loss = vmd(day_vectors, training=True)
    assert y_logits.shape == (4, 2)
    assert kl_loss.numpy() >= 0.0


def test_temporal_attention_returns_nonnegative_scalar_aux_loss():
    ata = TemporalAttention()
    hidden_states = tf.random.normal((4, 5, 150))
    aux_loss = ata(hidden_states)
    assert aux_loss.shape == ()
    assert aux_loss.numpy() >= 0.0


def test_kl_lambda_starts_near_zero_and_rises():
    assert kl_lambda(0, start_step=0, anneal_rate=0.005) < 0.01
    assert kl_lambda(2000, start_step=0, anneal_rate=0.005) > 0.9
