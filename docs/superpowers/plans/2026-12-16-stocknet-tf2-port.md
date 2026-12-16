# StockNet TF2 Port Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port the StockNet "hedge" variant (Market Information Encoder, Variational Movement Decoder, Attentive Temporal Auxiliary) from Python 2 / TensorFlow 1 to Python 3 / TensorFlow 2 (Keras), validated end-to-end on a real subset of the stocknet-dataset, exposing a stable `predict_movement()` interface for the blockchain anchoring plan to consume.

**Architecture:** Three Keras layers (`MarketInfoEncoder`, `VariationalMovementDecoder`, `TemporalAttention`) composed into a single `HedgeModel(tf.keras.Model)` with a custom `train_step` implementing the classification + KL-annealed + temporal-auxiliary loss from the original paper; a `tf.data` pipeline turns raw tweet/price data into windowed 5-day batches; `predict.py` wraps a trained checkpoint for single-stock/date predictions.

**Tech Stack:** Python 3, TensorFlow 2 (Keras), tf.data, NumPy, PyYAML, pytest.

**Spec:** `docs/superpowers/specs/2026-12-16-stocknet-tf2-port-design.md`

## Global Constraints

- Target stack: Python 3 + TensorFlow 2 / Keras — never `tf.compat.v1`.
- Window: `max_n_days=5`, `max_n_msgs=30`, `max_n_words=40` (config.yml values, carried over verbatim).
- Model sizes: `word_embed_size=50`, `stock_embed_size=150`, `mel_h_size=100`, `h_size=150`, `g_size=50`, `y_size=2` (config.yml values, carried over verbatim).
- Loss weighting: `alpha=0.5` (temporal auxiliary weight), `kl_lambda_anneal_rate=0.005`, `kl_lambda_start_step=0` (config.yml values, carried over verbatim).
- Only the `hedge` variant (MIE + VMD + ATA) is in scope; `tech`/`fund`/`discriminative` are out of scope for this plan.
- Only a validation-scale run is required (loss decreases, a prediction is produced on a data subset) — full-scale training to convergence on all 88 stocks is explicitly out of scope.
- Must run on CPU; use a GPU automatically when `tf.config.list_physical_devices('GPU')` is non-empty.
- No hardcoded absolute paths — data/resource locations come from `src/config.py`.

## Review Focus

- A stock/date with no tweets that day (common — not every stock is tweeted about daily): the pipeline must still produce a 5-day window with a zero-padded message slot, not crash or silently drop the day.
- A word not in the GloVe vocabulary (OOV tweet text): must map to a defined `<unk>` embedding row, not raise `KeyError`.
- A prediction window whose dates straddle the train/dev/test boundaries (`2015-08-01`, `2015-10-01` from config.yml): each date must land in exactly one split, never both.
- `predict_movement()` called for a date with fewer than `max_n_days` trailing days of history available (e.g., right at the dataset's start): must raise a clear error rather than silently predicting on a short window.
- The KL-annealing term at training step 0: must start at (or near) 0, not jump straight to `constant_kl_lambda`, or the variational decoder collapses from step 1.

---

## File Structure

- Create: `src/config.py` — loads `config.yml` into a typed `Config` dataclass.
- Create: `src/data_pipeline.py` — tweet/price loading, GloVe lookup, windowing, `tf.data.Dataset` builder.
- Create: `src/layers.py` — `MarketInfoEncoder`, `VariationalMovementDecoder`, `TemporalAttention` Keras layers, `kl_lambda()` helper.
- Create: `src/model.py` — `HedgeModel(tf.keras.Model)` composing the three layers, with a custom `train_step`.
- Create: `src/train.py` — CLI entry point: builds dataset + model from config, trains, saves a checkpoint.
- Create: `src/predict.py` — loads a checkpoint, exposes `predict_movement()`.
- Create: `scripts/fetch_data.py` — clones `stocknet-dataset`, downloads/extracts the GloVe Twitter embeddings.
- Test: `tests/test_config.py`, `tests/test_data_pipeline.py`, `tests/test_layers.py`, `tests/test_model.py`, `tests/test_predict.py`, `tests/test_fetch_data.py`.

---

### Task 1: Config loader

**Files:**
- Create: `src/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `Config` dataclass with fields `max_n_days: int`, `max_n_msgs: int`, `max_n_words: int`, `word_embed_size: int`, `stock_embed_size: int`, `mel_h_size: int`, `h_size: int`, `g_size: int`, `y_size: int`, `batch_size: int`, `n_epochs: int`, `alpha: float`, `kl_lambda_anneal_rate: float`, `kl_lambda_start_step: int`, `constant_kl_lambda: float`, `train_start_date: str`, `train_end_date: str`, `dev_start_date: str`, `dev_end_date: str`, `test_start_date: str`, `test_end_date: str`, `data_dir: str`, `glove_path: str`, `vocab_path: str`; and `load_config(path: str) -> Config`.

- [ ] **Step 1: Write the failing test**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError` or `ImportError` (`src.config` does not exist yet).

- [ ] **Step 3: Implement `Config` and `load_config(path: str) -> Config` in `src/config.py`**

Use `PyYAML` to parse the file and `dataclasses.dataclass` for `Config`. Flatten the `model`/`dates`/`paths` sections into the single dataclass using the exact field names above.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_config.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/config.py tests/test_config.py
git commit -m "feat: add TF2 config loader"
```

---

### Task 2: Data pipeline — windowing, padding, vocabulary

**Files:**
- Create: `src/data_pipeline.py`
- Test: `tests/test_data_pipeline.py`

**Interfaces:**
- Consumes: `Config` from Task 1.
- Produces: `load_vocab(vocab_path: str) -> dict[str, int]` with `"<unk>"` reserved at index 0. `build_dataset(config: Config, split: str, data: list[dict]) -> tf.data.Dataset` — `split` is one of `"train"`, `"dev"`, `"test"`; `data` is a list of per-stock-day records `{"stock": str, "date": str, "tweets": list[list[str]], "price": list[float], "label": int}` (one record per stock per calendar day; `"tweets"` is a list of tokenized messages, possibly empty). The dataset yields batches with keys `"word_ids"` (shape `(batch, max_n_days, max_n_msgs, max_n_words)`, int32), `"n_msgs"` (shape `(batch, max_n_days)`, int32 — actual message count per day, for masking), `"price"` (shape `(batch, max_n_days, 3)`, float32), `"label"` (shape `(batch,)`, int32 in `{0, 1}`).
- Produces: `assign_split(date: str, config: Config) -> str | None` returning `"train"`, `"dev"`, `"test"`, or `None` if outside all three ranges.

- [ ] **Step 1: Write the failing tests**

```python
def test_assign_split_boundaries_are_exclusive_to_one_split(toy_config):
    assert assign_split("2015-07-31", toy_config) == "train"
    assert assign_split("2015-08-01", toy_config) == "dev"
    assert assign_split("2015-10-01", toy_config) == "test"

def test_day_with_no_tweets_is_zero_padded_not_dropped(toy_config):
    vocab = {"<unk>": 0, "buy": 1}
    records = [
        {"stock": "AAPL", "date": "2016-01-04", "tweets": [["buy"]], "price": [0.1, 0.2, 0.3], "label": 1},
        {"stock": "AAPL", "date": "2016-01-05", "tweets": [], "price": [0.0, 0.0, 0.0], "label": 1},
        # ... 3 more days to complete a 5-day window
    ]
    ds = build_dataset(toy_config, "test", records)
    batch = next(iter(ds))
    assert batch["n_msgs"][0][1].numpy() == 0          # second day has zero messages
    assert (batch["word_ids"][0][1].numpy() == 0).all()  # padded, not raising

def test_oov_word_maps_to_unk_index(toy_config):
    vocab = {"<unk>": 0, "buy": 1}
    assert tokens_to_ids(["buy", "zzzznotaword"], vocab) == [1, 0]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_data_pipeline.py -v`
Expected: FAIL (`src.data_pipeline` does not exist yet).

- [ ] **Step 3: Implement `load_vocab`, `tokens_to_ids`, `assign_split`, `build_dataset` in `src/data_pipeline.py`**

`assign_split` compares `date` against `config.train_start_date`/`train_end_date`/`dev_start_date`/`dev_end_date`/`test_start_date`/`test_end_date` using half-open intervals (`start <= date < end`) so boundary dates belong to exactly one split. `build_dataset` groups `data` by `(stock, window ending at date)`, pads missing days/messages/words with index `0`, and builds a `tf.data.Dataset.from_generator(...).batch(config.batch_size)`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_data_pipeline.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/data_pipeline.py tests/test_data_pipeline.py
git commit -m "feat: add TF2 data pipeline with windowing and padding"
```

---

### Task 3: Keras layers — MIE, VMD, ATA, KL annealing

**Files:**
- Create: `src/layers.py`
- Test: `tests/test_layers.py`

**Interfaces:**
- Consumes: `Config` from Task 1.
- Produces:
  - `MarketInfoEncoder(word_embed_size=50, stock_embed_size=150, mel_h_size=100)` — `call(word_ids, price, n_msgs)` returns `day_vectors` shape `(batch, max_n_days, mel_h_size)`.
  - `VariationalMovementDecoder(h_size=150, g_size=50, y_size=2)` — `call(day_vectors, training=False)` returns `(y_logits, kl_loss)`: `y_logits` shape `(batch, y_size)`, `kl_loss` a scalar `tf.Tensor`.
  - `TemporalAttention()` — `call(hidden_states)` returns `aux_loss`, a scalar `tf.Tensor`.
  - `kl_lambda(step: int, start_step: int = 0, anneal_rate: float = 0.005) -> float` — `0.0` while `step <= start_step`, rising thereafter, asymptoting toward `1.0`.

- [ ] **Step 1: Write the failing tests**

```python
def test_market_info_encoder_output_shape():
    mie = MarketInfoEncoder(word_embed_size=50, stock_embed_size=150, mel_h_size=100)
    word_ids = tf.zeros((4, 5, 30, 40), dtype=tf.int32)
    price = tf.zeros((4, 5, 3), dtype=tf.float32)
    n_msgs = tf.zeros((4, 5), dtype=tf.int32)
    day_vectors = mie(word_ids, price, n_msgs)
    assert day_vectors.shape == (4, 5, 100)

def test_variational_movement_decoder_returns_logits_and_positive_kl():
    vmd = VariationalMovementDecoder(h_size=150, g_size=50, y_size=2)
    day_vectors = tf.random.normal((4, 5, 100))
    y_logits, kl_loss = vmd(day_vectors, training=True)
    assert y_logits.shape == (4, 2)
    assert kl_loss.numpy() >= 0.0

def test_kl_lambda_starts_near_zero_and_rises():
    assert kl_lambda(0, start_step=0, anneal_rate=0.005) < 0.01
    assert kl_lambda(2000, start_step=0, anneal_rate=0.005) > 0.9
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_layers.py -v`
Expected: FAIL (`src.layers` does not exist yet).

- [ ] **Step 3: Implement `MarketInfoEncoder`, `VariationalMovementDecoder`, `TemporalAttention`, `kl_lambda` in `src/layers.py`**

`MarketInfoEncoder`: word embeddings → GRU over words → mask-weighted mean over messages (using `n_msgs` to zero out padding) → concat with `price` → GRU over the 5-day sequence to `mel_h_size`. `VariationalMovementDecoder`: a GRU over `day_vectors` producing mean/logvar for a reparameterized latent `z` at each step, KL divergence against a standard normal prior summed over days, and a dense layer from the final latent state to `y_logits`. `kl_lambda`: `1 / (1 + exp(-anneal_rate * (step - start_step)))` rescaled so it is `~0` at `step == start_step` (standard sigmoid KL annealing).

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_layers.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/layers.py tests/test_layers.py
git commit -m "feat: add MIE, VMD, temporal attention layers and KL annealing"
```

---

### Task 4: HedgeModel composition with custom train_step

**Files:**
- Create: `src/model.py`
- Test: `tests/test_model.py`

**Interfaces:**
- Consumes: `MarketInfoEncoder`, `VariationalMovementDecoder`, `TemporalAttention`, `kl_lambda` from Task 3; `Config` from Task 1.
- Produces: `HedgeModel(config: Config)` — a `tf.keras.Model` subclass with `call(inputs, training=False) -> y_logits` and a custom `train_step(data) -> dict[str, tf.Tensor]` returning at least `{"loss": ..., "classification_loss": ..., "kl_loss": ..., "aux_loss": ...}`. Tracks an internal step counter for `kl_lambda`.

- [ ] **Step 1: Write the failing test**

```python
def test_train_step_returns_finite_loss(toy_batch):
    model = HedgeModel(toy_config)
    model.compile(optimizer=tf.keras.optimizers.Adam(0.001))
    metrics = model.train_step(toy_batch)
    assert tf.math.is_finite(metrics["loss"])

def test_loss_decreases_over_repeated_steps_on_one_batch(toy_batch):
    model = HedgeModel(toy_config)
    model.compile(optimizer=tf.keras.optimizers.Adam(0.01))
    first_loss = model.train_step(toy_batch)["loss"].numpy()
    for _ in range(4):
        last_loss = model.train_step(toy_batch)["loss"].numpy()
    assert last_loss < first_loss
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_model.py -v`
Expected: FAIL (`src.model` does not exist yet).

- [ ] **Step 3: Implement `HedgeModel` in `src/model.py`**

`train_step` computes: classification loss = sparse softmax cross-entropy between `batch["label"]` and `y_logits`; total loss = `classification_loss + kl_lambda(self._step, config.kl_lambda_start_step, config.kl_lambda_anneal_rate) * kl_loss + config.alpha * aux_loss`; applies gradients via `self.optimizer`; increments `self._step`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_model.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/model.py tests/test_model.py
git commit -m "feat: compose HedgeModel with custom variational train_step"
```

---

### Task 5: Training CLI (validation-scale run)

**Files:**
- Create: `src/train.py`

**Interfaces:**
- Consumes: `build_dataset` (Task 2), `HedgeModel` (Task 4), `Config`/`load_config` (Task 1).
- Produces: `main(config_path: str, n_stocks: int | None = None, n_epochs: int | None = None) -> str` returning the checkpoint directory path. CLI: `python -m src.train --config src/config.yml --n-stocks 5 --n-epochs 2`.

- [ ] **Step 1: Write the failing test**

```python
def test_main_trains_on_subset_and_saves_checkpoint(tmp_path, toy_dataset_files):
    checkpoint_dir = main(config_path=toy_dataset_files["config"], n_stocks=2, n_epochs=1)
    assert Path(checkpoint_dir).exists()
    assert any(Path(checkpoint_dir).iterdir())
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_train.py -v`
Expected: FAIL (`src.train` does not exist yet).

- [ ] **Step 3: Implement `main` and the CLI in `src/train.py`**

Loads `Config`, restricts the loaded records to `n_stocks` distinct stocks when given, builds train/dev datasets via `build_dataset`, trains a `HedgeModel` for `n_epochs` (or `config.n_epochs` when not given) epochs using `model.fit(...)`, saves a checkpoint with `model.save_weights(...)` under a timestamped directory, and returns that directory.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_train.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/train.py tests/test_train.py
git commit -m "feat: add training CLI for validation-scale runs"
```

---

### Task 6: Prediction interface

**Files:**
- Create: `src/predict.py`
- Test: `tests/test_predict.py`

**Interfaces:**
- Consumes: `Config` (Task 1), `HedgeModel` checkpoint (Task 5), `build_dataset`/`assign_split` helpers (Task 2) for assembling the trailing window.
- Produces: `predict_movement(stock: str, date: str, checkpoint_dir: str, config: Config, data: list[dict]) -> dict` returning `{"stock": str, "date": str, "prediction": "up" | "down", "confidence": float}`. Defines and raises `InsufficientHistoryError(Exception)` when fewer than `config.max_n_days` trailing days of records exist for `stock` strictly before `date`.

- [ ] **Step 1: Write the failing tests**

```python
def test_predict_movement_raises_on_insufficient_history(toy_config, toy_checkpoint):
    with pytest.raises(InsufficientHistoryError):
        predict_movement("AAPL", "2014-01-02", toy_checkpoint, toy_config, data=[])

def test_predict_movement_returns_up_or_down(toy_config, toy_checkpoint, five_days_of_aapl):
    result = predict_movement("AAPL", "2016-01-08", toy_checkpoint, toy_config, five_days_of_aapl)
    assert result["stock"] == "AAPL"
    assert result["date"] == "2016-01-08"
    assert result["prediction"] in ("up", "down")
    assert 0.0 <= result["confidence"] <= 1.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_predict.py -v`
Expected: FAIL (`src.predict` does not exist yet).

- [ ] **Step 3: Implement `InsufficientHistoryError` and `predict_movement` in `src/predict.py`**

Assembles the trailing `config.max_n_days`-day window for `stock` ending the day before `date` from `data`; raises `InsufficientHistoryError` first if fewer days exist; otherwise loads `HedgeModel` weights from `checkpoint_dir`, runs `call(...)`, applies `tf.nn.softmax` to `y_logits`, and maps `argmax == 1` to `"up"` / `argmax == 0` to `"down"`, with `confidence` the softmax probability of the chosen class.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_predict.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/predict.py tests/test_predict.py
git commit -m "feat: add predict_movement interface for downstream consumers"
```

---

### Task 7: Dataset and embeddings fetch script

**Files:**
- Create: `scripts/fetch_data.py`
- Test: `tests/test_fetch_data.py`

**Interfaces:**
- Produces: `fetch_dataset(dest_dir: str, git_clone=subprocess.run) -> None` (shallow-clones `https://github.com/yumoxu/stocknet-dataset.git` into `dest_dir`). `fetch_glove(dest_dir: str, dim: int = 50, downloader=urllib.request.urlretrieve) -> None` (downloads the GloVe Twitter zip and extracts only `glove.twitter.27B.{dim}d.txt`). CLI: `python scripts/fetch_data.py --dest data/`.

- [ ] **Step 1: Write the failing tests**

```python
def test_fetch_dataset_invokes_git_clone_with_expected_url(tmp_path):
    calls = []
    fetch_dataset(str(tmp_path), git_clone=lambda *a, **k: calls.append((a, k)))
    assert "stocknet-dataset" in str(calls[0])

def test_fetch_glove_extracts_only_requested_dimension(tmp_path, fixture_glove_zip):
    fetch_glove(str(tmp_path), dim=50, downloader=lambda url, path: shutil.copy(fixture_glove_zip, path))
    assert (tmp_path / "glove.twitter.27B.50d.txt").exists()
    assert not (tmp_path / "glove.twitter.27B.100d.txt").exists()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_fetch_data.py -v`
Expected: FAIL (`scripts.fetch_data` does not exist yet).

- [ ] **Step 3: Implement `fetch_dataset` and `fetch_glove` in `scripts/fetch_data.py`**

`fetch_dataset` calls `git_clone(["git", "clone", "--depth", "1", "https://github.com/yumoxu/stocknet-dataset.git", dest_dir])`. `fetch_glove` downloads the zip to a temp file via `downloader`, then uses `zipfile.ZipFile` to extract only the member named `glove.twitter.27B.{dim}d.txt` into `dest_dir`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_fetch_data.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add scripts/fetch_data.py tests/test_fetch_data.py
git commit -m "feat: add stocknet-dataset and GloVe fetch script"
```
