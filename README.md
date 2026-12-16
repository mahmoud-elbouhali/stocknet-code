# stocknet-code

This repository releases the code for stock movement prediction from tweets and historical stock prices. Please cite the following paper [[bib](https://aclanthology.info/papers/P18-1183/p18-1183.bib)] if you use this code,  

Yumo Xu and Shay B. Cohen. 2018. [Stock Movement Prediction from Tweets and Historical Prices](http://aclweb.org/anthology/P18-1183). In Proceedings of the 56st Annual Meeting of the Association for Computational Linguistics. Melbourne, Australia, volume 1.
> Stock movement prediction is a challenging problem: the market is highly *stochastic*, and we make *temporally-dependent* predictions from *chaotic* data. We treat these three complexities and present a novel deep generative model jointly exploiting text and price signals for this task. Unlike the case with discriminative or topic modeling, our model introduces recurrent, continuous latent variables for a better treatment of stochasticity, and uses neural variational inference to address the intractable posterior inference. We also provide a hybrid objective with  temporal auxiliary to flexibly capture predictive dependencies. We demonstrate the state-of-the-art performance of our proposed model on a new stock movement prediction dataset which we collected.

Should you have any query please contact me at [yumo.xu@ed.ac.uk](mailto:yumo.xu@ed.ac.uk).

## Dependencies
- Python 2.7.11
- Tensorflow 1.4.0
- Scipy 1.0.0
- NLTK 3.2.5

## Directories
- src: source files;
- res: resource files including,
    - Vocabulary file `vocab.txt`;
    - Pre-trained embeddings of [GloVe](https://github.com/stanfordnlp/GloVe). We used the GloVe obtained from the Twitter corpora which you could download [here](http://nlp.stanford.edu/data/wordvecs/glove.twitter.27B.zip).
- data: datasets consisting of tweets and prices which you could download [here](https://github.com/yumoxu/stocknet-dataset).

## Configurations
Model configurations are listed in `config.yml` where you could set `variant_type` to *hedge, tech, fund* or *discriminative* to get four corresponding model variants, HedgeFundAnalyst, TechincalAnalyst, FundamentalAnalyst or DiscriminativeAnalyst described in the paper. 

Additionally, when you set `variant_type=hedge, alpha=0`, you would acquire IndependentAnalyst without any auxiliary effects. 

## Running (original, Python 2.7 / TensorFlow 1.4)

After configuration, use `sh src/run.sh` in your terminal to start model learning and test the model after the training is completed. If you would like to do them separately, simply comment out `exe.train_and_dev()` or `exe.restore_and_test()` in `Main.py`.

## TensorFlow 2 port + blockchain prediction anchor

This fork ports the `hedge` variant (`MarketInfoEncoder` + `VariationalMovementDecoder` +
`TemporalAttention`) to Python 3 / TensorFlow 2 (Keras), and adds a Solidity contract that
anchors each prediction's `(stock, date, up/down)` on a local blockchain. See
`docs/superpowers/specs/2026-12-16-stocknet-tf2-port-design.md` for the design.

### Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
npm install
```

### 1. Fetch the real dataset and GloVe embeddings

```bash
python scripts/fetch_data.py --dest data --res-dest res
```

This clones [stocknet-dataset](https://github.com/yumoxu/stocknet-dataset) directly into
`data/` (so `data/price/preprocessed/` and `data/tweet/preprocessed/` match `config.yml`'s
`paths.data`) and extracts the 50d GloVe Twitter vectors into `res/`.

### 2. Train

```bash
python -m src.train --config src/config.yml --n-stocks 5 --n-epochs 2
```

Prints the checkpoint directory (`checkpoints/<timestamp>/`) on success. `--n-stocks` and
`--n-epochs` let you run a quick validation-scale pass instead of the full 88-stock,
15-epoch configuration in `config.yml`.

### 3. Predict

```bash
python -m src.predict --config src/config.yml --checkpoint-dir checkpoints/<timestamp> \
  --stock AAPL --date 2016-01-04
```

### 4. Anchor a prediction on-chain

```bash
npx hardhat node                                    # terminal 1: local chain
npx hardhat run scripts/deploy.js --network localhost  # terminal 2: writes deployed_address.json
python scripts/predict_and_anchor.py --config src/config.yml \
  --checkpoint-dir checkpoints/<timestamp> --stock AAPL --date 2016-01-04
```

`scripts/predict_and_anchor.py` runs `src.predict.predict_movement` and records the result
with `src.blockchain_client.record_prediction` in one step. `scripts/demo_verify.py --stock
AAPL --date 2016-01-04` reads a prediction back from the contract to confirm it was anchored.