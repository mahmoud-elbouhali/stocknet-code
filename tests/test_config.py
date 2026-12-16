from src.config import load_config


def test_load_config_loads_the_real_project_config_yml():
    config = load_config("src/config.yml")
    assert config.max_n_days == 5
    assert config.max_n_msgs == 30
    assert config.batch_size == 32
    assert config.data_dir == "data/"
    assert config.glove_path == "res/glove.twitter.27B.50d.txt"
    assert config.vocab_path == "res/vocab.txt"


def test_load_config_reads_model_and_date_fields(tmp_path):
    config_yml = tmp_path / "config.yml"
    config_yml.write_text("""
model:
  max_n_days: 5
  max_n_msgs: 30
  max_n_words: 40
  word_embed_size: 50
  stock_embed_size: 150
  mel_h_size: 100
  h_size: 150
  g_size: 50
  y_size: 2
  batch_size: 32
  n_epochs: 15
  alpha: 0.5
  kl_lambda_anneal_rate: 0.005
  kl_lambda_start_step: 0
  constant_kl_lambda: 0.1
dates:
  train_start_date: '2014-01-01'
  train_end_date: '2015-08-01'
  dev_start_date: '2015-08-01'
  dev_end_date: '2015-10-01'
  test_start_date: '2015-10-01'
  test_end_date: '2016-01-01'
paths:
  data_dir: 'data/'
  glove_path: 'res/glove.twitter.27B.50d.txt'
  vocab_path: 'res/vocab.txt'
""")
    config = load_config(str(config_yml))
    assert config.max_n_days == 5
    assert config.max_n_msgs == 30
    assert config.alpha == 0.5
    assert config.train_start_date == '2014-01-01'
    assert config.dev_start_date == '2015-08-01'
