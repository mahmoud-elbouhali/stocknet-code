import json
import os
import signal
import socket
import subprocess
import time
from pathlib import Path

import tensorflow as tf
import pytest
from web3 import Web3

from src.config import Config
from src.data_pipeline import load_vocab
from src.model import HedgeModel

REPO_ROOT = Path(__file__).resolve().parent.parent
HARDHAT_URL = "http://127.0.0.1:8545"


@pytest.fixture
def toy_config():
    return Config(
        max_n_days=5,
        max_n_msgs=30,
        max_n_words=40,
        word_embed_size=50,
        stock_embed_size=150,
        mel_h_size=100,
        h_size=150,
        g_size=50,
        y_size=2,
        batch_size=32,
        n_epochs=15,
        alpha=0.5,
        kl_lambda_anneal_rate=0.005,
        kl_lambda_start_step=0,
        constant_kl_lambda=0.1,
        train_start_date="2014-01-01",
        train_end_date="2015-08-01",
        dev_start_date="2015-08-01",
        dev_end_date="2015-10-01",
        test_start_date="2015-10-01",
        test_end_date="2016-02-01",
        data_dir="data/",
        glove_path="res/glove.twitter.27B.50d.txt",
        vocab_path="res/vocab.txt",
    )


@pytest.fixture
def toy_batch(toy_config):
    tf.keras.utils.set_random_seed(42)
    batch_size = 4
    return {
        "word_ids": tf.random.uniform(
            (batch_size, toy_config.max_n_days, toy_config.max_n_msgs, toy_config.max_n_words),
            maxval=100,
            dtype=tf.int32,
        ),
        "n_msgs": tf.random.uniform(
            (batch_size, toy_config.max_n_days), maxval=toy_config.max_n_msgs, dtype=tf.int32
        ),
        "price": tf.random.normal((batch_size, toy_config.max_n_days, 3)),
        "label": tf.random.uniform((batch_size,), maxval=2, dtype=tf.int32),
    }


@pytest.fixture
def toy_checkpoint(tmp_path, toy_config, toy_batch):
    vocab_size = len(load_vocab(toy_config.vocab_path))
    model = HedgeModel(toy_config, vocab_size=vocab_size)
    model(toy_batch)
    checkpoint_dir = tmp_path / "checkpoint"
    checkpoint_dir.mkdir()
    model.save_weights(str(checkpoint_dir / "model.weights.h5"))
    return str(checkpoint_dir)


def _port_is_free(host: str, port: int, retries: int = 20, delay: float = 0.1) -> bool:
    for _ in range(retries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            if probe.connect_ex((host, port)) != 0:
                return True
        time.sleep(delay)
    return False


@pytest.fixture
def local_hardhat_node():
    if not _port_is_free("127.0.0.1", 8545):
        raise RuntimeError(
            "port 8545 is already in use; stop whatever is bound to it before running these tests "
            "(otherwise this fixture could silently talk to that process instead of its own node)"
        )
    proc = subprocess.Popen(
        ["npx", "hardhat", "node"],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    w3 = Web3(Web3.HTTPProvider(HARDHAT_URL))
    try:
        for _ in range(60):
            if proc.poll() is not None:
                raise RuntimeError("hardhat node exited early:\n" + proc.stdout.read())
            try:
                if w3.is_connected():
                    break
            except Exception:
                pass
            time.sleep(0.5)
        else:
            raise RuntimeError("hardhat node did not become reachable in time")
        yield HARDHAT_URL
    finally:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=10)


@pytest.fixture
def deployed_registry(local_hardhat_node, tmp_path):
    deployed_address_path = tmp_path / "deployed_address.json"
    subprocess.run(
        ["npx", "hardhat", "run", "scripts/deploy.js", "--network", "localhost"],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "DEPLOYED_ADDRESS_PATH": str(deployed_address_path)},
    )
    deployed = json.loads(deployed_address_path.read_text())
    w3 = Web3(Web3.HTTPProvider(local_hardhat_node))
    account = w3.eth.accounts[0]
    return w3, deployed["address"], deployed["abi"], account
