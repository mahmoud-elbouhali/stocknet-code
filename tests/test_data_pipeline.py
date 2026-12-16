import numpy as np

from src.data_pipeline import assign_split, build_dataset, load_glove_embeddings, tokens_to_ids


def test_assign_split_boundaries_are_exclusive_to_one_split(toy_config):
    assert assign_split("2015-07-31", toy_config) == "train"
    assert assign_split("2015-08-01", toy_config) == "dev"
    assert assign_split("2015-10-01", toy_config) == "test"


def test_assign_split_returns_none_outside_all_ranges(toy_config):
    assert assign_split("2016-02-01", toy_config) is None
    assert assign_split("2013-12-31", toy_config) is None


def _six_days_of_aapl(target_label):
    return [
        {"stock": "AAPL", "date": "2016-01-04", "tweets": [["buy"]], "price": [0.1, 0.2, 0.3], "label": 1},
        {"stock": "AAPL", "date": "2016-01-05", "tweets": [], "price": [0.0, 0.0, 0.0], "label": 1},
        {"stock": "AAPL", "date": "2016-01-06", "tweets": [["hold"]], "price": [0.0, 0.1, 0.0], "label": 0},
        {"stock": "AAPL", "date": "2016-01-07", "tweets": [["sell"]], "price": [0.0, -0.1, 0.0], "label": 0},
        {"stock": "AAPL", "date": "2016-01-08", "tweets": [["buy"], ["buy"]], "price": [0.1, 0.0, 0.1], "label": 1},
        {"stock": "AAPL", "date": "2016-01-09", "tweets": [["rumor"]], "price": [9.9, 9.9, 9.9], "label": target_label},
    ]


def test_day_with_no_tweets_is_zero_padded_not_dropped(toy_config):
    records = _six_days_of_aapl(target_label=0)
    ds = build_dataset(toy_config, "test", records)
    batch = next(iter(ds))
    assert batch["n_msgs"][0][1].numpy() == 0
    assert (batch["word_ids"][0][1].numpy() == 0).all()


def test_full_window_has_expected_shapes_and_label(toy_config):
    records = _six_days_of_aapl(target_label=0)
    ds = build_dataset(toy_config, "test", records)
    batch = next(iter(ds))
    assert batch["word_ids"].shape == (1, 5, 30, 40)
    assert batch["n_msgs"].shape == (1, 5)
    assert batch["price"].shape == (1, 5, 3)
    assert batch["label"].shape == (1,)
    assert batch["label"][0].numpy() == 0
    assert batch["n_msgs"][0][4].numpy() == 2


def test_window_excludes_the_target_days_own_price_and_label(toy_config):
    # Regression test: the window fed to the model must never contain the
    # target day's own price or tweets — only the label may come from it.
    # Without this, the model could trivially read the label off its own
    # input instead of learning anything.
    records = _six_days_of_aapl(target_label=1)
    ds = build_dataset(toy_config, "test", records)
    batch = next(iter(ds))
    target_price = records[-1]["price"]
    for day_price in batch["price"][0].numpy().tolist():
        assert day_price != target_price
    assert batch["label"][0].numpy() == 1


def test_oov_word_maps_to_unk_index():
    vocab = {"<unk>": 0, "buy": 1}
    assert tokens_to_ids(["buy", "zzzznotaword"], vocab) == [1, 0]


def test_load_glove_embeddings_fills_known_words_and_zeros_the_rest(tmp_path):
    glove_path = tmp_path / "glove.txt"
    glove_path.write_text("buy 0.1 0.2 0.3 0.4\nnow -0.5 -0.6 -0.7 -0.8\n")
    vocab = {"<unk>": 0, "buy": 1, "now": 2, "sell": 3}

    embeddings = load_glove_embeddings(str(glove_path), vocab, embed_dim=4)

    assert embeddings.shape == (4, 4)
    np.testing.assert_allclose(embeddings[vocab["buy"]], [0.1, 0.2, 0.3, 0.4], rtol=1e-6)
    np.testing.assert_allclose(embeddings[vocab["now"]], [-0.5, -0.6, -0.7, -0.8], rtol=1e-6)
    np.testing.assert_allclose(embeddings[vocab["sell"]], [0.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(embeddings[vocab["<unk>"]], [0.0, 0.0, 0.0, 0.0])
