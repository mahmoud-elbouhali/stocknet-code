import json
from pathlib import Path

import pytest

from src.train import main


@pytest.fixture
def toy_dataset_files(tmp_path):
    data_dir = tmp_path / "dataset"
    price_dir = data_dir / "price" / "preprocessed"
    price_dir.mkdir(parents=True)
    tweet_dir = data_dir / "tweet" / "preprocessed"

    prices = {
        "AAPL": ["2016-01-01\t0.01\tX\t10.0\t9.0\t9.5", "2016-01-02\t-0.02\tX\t10.1\t9.1\t9.6",
                 "2016-01-03\t0.03\tX\t10.2\t9.2\t9.7", "2016-01-04\t-0.04\tX\t10.3\t9.3\t9.8",
                 "2016-01-05\t0.05\tX\t10.4\t9.4\t9.9", "2016-01-06\t-0.06\tX\t10.5\t9.5\t10.0"],
        "GOOG": ["2016-01-01\t-0.01\tX\t20.0\t19.0\t19.5", "2016-01-02\t0.02\tX\t20.1\t19.1\t19.6",
                 "2016-01-03\t-0.03\tX\t20.2\t19.2\t19.7", "2016-01-04\t0.04\tX\t20.3\t19.3\t19.8",
                 "2016-01-05\t-0.05\tX\t20.4\t19.4\t19.9", "2016-01-06\t0.06\tX\t20.5\t19.5\t20.0"],
    }
    for stock, lines in prices.items():
        (price_dir / f"{stock}.txt").write_text("\n".join(lines) + "\n")
        stock_tweet_dir = tweet_dir / stock
        stock_tweet_dir.mkdir(parents=True)
        (stock_tweet_dir / "2016-01-01").write_text(json.dumps({"text": ["buy", "now"]}) + "\n")

    vocab_path = tmp_path / "vocab.txt"
    vocab_path.write_text(json.dumps(["buy", "now"]))

    config_yml = tmp_path / "config.yml"
    config_yml.write_text(f"""
model:
  max_n_days: 2
  max_n_msgs: 3
  max_n_words: 4
  word_embed_size: 8
  stock_embed_size: 8
  mel_h_size: 8
  h_size: 8
  g_size: 4
  y_size: 2
  batch_size: 2
  n_epochs: 1
  alpha: 0.5
  kl_lambda_anneal_rate: 0.005
  kl_lambda_start_step: 0
  constant_kl_lambda: 0.1
dates:
  train_start_date: '2016-01-01'
  train_end_date: '2016-01-05'
  dev_start_date: '2016-01-05'
  dev_end_date: '2016-01-07'
  test_start_date: '2016-01-07'
  test_end_date: '2016-01-08'
paths:
  data_dir: '{data_dir}'
  glove_path: 'unused'
  vocab_path: '{vocab_path}'
""")
    return {"config": str(config_yml)}


def test_main_trains_on_subset_and_saves_checkpoint(tmp_path, toy_dataset_files):
    checkpoint_dir = main(
        config_path=toy_dataset_files["config"],
        n_stocks=2,
        n_epochs=1,
        checkpoint_root=str(tmp_path / "checkpoints"),
    )
    assert Path(checkpoint_dir).exists()
    assert any(Path(checkpoint_dir).iterdir())
