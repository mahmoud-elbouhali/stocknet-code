# Blockchain Prediction Anchor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deploy a real Solidity smart contract to a local Hardhat Ethereum network that records each StockNet prediction immutably (any attempt to overwrite an existing record reverts), and provide a Python client that the TF2 port's `predict_movement()` output can be anchored to and later verified from.

**Architecture:** A `PredictionRegistry.sol` contract keyed by `keccak256(stock, date)` stores `{isUp, timestamp, exists}` once per key and reverts on a second write to the same key; a Hardhat project provides the local network, deployment script, and contract tests; a `web3.py` client (`blockchain_client.py`) wraps `record_prediction()` / `get_prediction()` against the deployed contract.

**Tech Stack:** Solidity, Hardhat, Mocha/Chai (contract tests), Node.js, Python 3, web3.py, pytest.

**Spec:** `docs/superpowers/specs/2026-12-16-stocknet-tf2-port-design.md`

## Global Constraints

- Must be a real deployed smart contract executed by a local Ethereum node (Hardhat Network, chainId `31337`) — never a file-based simulation of "immutability".
- No public testnet or mainnet in scope for this plan.
- Anchored data is the model's **predictions** only — `stock` (ticker string), `date` (ISO `YYYY-MM-DD` string), `isUp` (bool) and the block timestamp. Raw tweet/price data is explicitly out of scope for anchoring.
- Integration point: consumes the TF2 port plan's `predict_movement()` return shape — `{"stock": str, "date": str, "prediction": "up" | "down", "confidence": float}`.
- A prediction already recorded for a given `(stock, date)` key is immutable: any later `recordPrediction` call for the same key must revert, never silently overwrite.

## Review Focus

- Recording the same `(stock, date)` twice: the second call must revert — this is the core immutability guarantee; if it doesn't hold, the feature doesn't do what the course requires.
- An invalid `prediction` value from a caller bug (anything other than `"up"`/`"down"`): the Python client must raise before making any contract call, not coerce silently to a default.
- An invalid `date` format from a caller bug: the Python client must raise before making any contract call — a malformed key is unrecoverable later even though the string itself is not "wrong" on-chain.
- Querying a `(stock, date)` that was never recorded: `get_prediction()` must return `None`, clearly distinct from a real `"down"` record, never raise or return zeroed data.
- Running the deploy script twice (e.g., re-running the demo): must produce a fresh contract address each time and overwrite `deployed_address.json` accordingly, so the Python client is never left pointing at a stale address.

---

## File Structure

- Create: `contracts/PredictionRegistry.sol`
- Create: `hardhat.config.js`
- Create: `package.json`
- Create: `scripts/deploy.js` — deploys the contract, writes `deployed_address.json`.
- Create: `test/PredictionRegistry.test.js` — Hardhat/Mocha contract tests.
- Create: `test/deploy.test.js` — deploy-script tests.
- Create: `src/blockchain_client.py` — Python/web3.py client.
- Create: `scripts/demo_verify.py` — reads back a recorded prediction and prints proof of immutability.
- Test: `tests/test_blockchain_client.py`.

---

### Task 1: Hardhat project scaffold + record/emit path

**Files:**
- Create: `package.json`
- Create: `hardhat.config.js`
- Create: `contracts/PredictionRegistry.sol`
- Test: `test/PredictionRegistry.test.js`

**Interfaces:**
- Produces: `recordPrediction(string calldata stock, string calldata date, bool isUp) external`; event `PredictionRecorded(string stock, string date, bool isUp, uint256 timestamp)`.

- [ ] **Step 1: Write the failing test**

```javascript
const { expect } = require("chai");

describe("PredictionRegistry", function () {
  it("records a prediction and emits PredictionRecorded", async function () {
    const Registry = await ethers.getContractFactory("PredictionRegistry");
    const registry = await Registry.deploy();
    await expect(registry.recordPrediction("AAPL", "2016-01-04", true))
      .to.emit(registry, "PredictionRecorded")
      .withArgs("AAPL", "2016-01-04", true, anyUint);
  });
});
```

(`anyUint` from `@nomicfoundation/hardhat-chai-matchers/withArgs` — add that package alongside Hardhat.)

- [ ] **Step 2: Run test to verify it fails**

Run: `npx hardhat test`
Expected: FAIL — `PredictionRegistry` contract/artifact does not exist yet.

- [ ] **Step 3: Implement `PredictionRegistry.sol`**

`pragma solidity ^0.8.20;`. A `struct Prediction { bool isUp; uint256 timestamp; bool exists; }`, `mapping(bytes32 => Prediction) private records`, key `keccak256(abi.encodePacked(stock, date))`. `recordPrediction` writes the struct and emits the event (no immutability check yet — that is Task 2).

- [ ] **Step 4: Run test to verify it passes**

Run: `npx hardhat test`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add package.json hardhat.config.js contracts/PredictionRegistry.sol test/PredictionRegistry.test.js
git commit -m "feat: scaffold PredictionRegistry contract with record/emit path"
```

---

### Task 2: Immutability guarantee

**Files:**
- Modify: `contracts/PredictionRegistry.sol`
- Modify: `test/PredictionRegistry.test.js`

**Interfaces:** unchanged from Task 1.

- [ ] **Step 1: Write the failing test**

```javascript
it("reverts when recording the same stock/date twice", async function () {
  const Registry = await ethers.getContractFactory("PredictionRegistry");
  const registry = await Registry.deploy();
  await registry.recordPrediction("AAPL", "2016-01-04", true);
  await expect(
    registry.recordPrediction("AAPL", "2016-01-04", false)
  ).to.be.revertedWith("PredictionRegistry: already recorded");
});
```

- [ ] **Step 2: Run test to verify it fails**

Run: `npx hardhat test`
Expected: FAIL — the second call currently succeeds and overwrites silently.

- [ ] **Step 3: Implement the immutability check in `recordPrediction`**

Add `require(!records[key].exists, "PredictionRegistry: already recorded");` before writing the struct.

- [ ] **Step 4: Run test to verify it passes**

Run: `npx hardhat test`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add contracts/PredictionRegistry.sol test/PredictionRegistry.test.js
git commit -m "feat: make PredictionRegistry entries immutable once recorded"
```

---

### Task 3: Read path

**Files:**
- Modify: `contracts/PredictionRegistry.sol`
- Modify: `test/PredictionRegistry.test.js`

**Interfaces:**
- Produces: `getPrediction(string calldata stock, string calldata date) external view returns (bool exists, bool isUp, uint256 timestamp)`.

- [ ] **Step 1: Write the failing tests**

```javascript
it("getPrediction returns exists=false for an unrecorded key", async function () {
  const Registry = await ethers.getContractFactory("PredictionRegistry");
  const registry = await Registry.deploy();
  const [exists] = await registry.getPrediction("AAPL", "2099-01-01");
  expect(exists).to.equal(false);
});

it("getPrediction returns the recorded values", async function () {
  const Registry = await ethers.getContractFactory("PredictionRegistry");
  const registry = await Registry.deploy();
  await registry.recordPrediction("AAPL", "2016-01-04", true);
  const [exists, isUp] = await registry.getPrediction("AAPL", "2016-01-04");
  expect(exists).to.equal(true);
  expect(isUp).to.equal(true);
});
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `npx hardhat test`
Expected: FAIL — `getPrediction` does not exist yet.

- [ ] **Step 3: Implement `getPrediction` in `contracts/PredictionRegistry.sol`**

Returns `(records[key].exists, records[key].isUp, records[key].timestamp)` for the same `key` computation as `recordPrediction`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `npx hardhat test`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add contracts/PredictionRegistry.sol test/PredictionRegistry.test.js
git commit -m "feat: add getPrediction read path to PredictionRegistry"
```

---

### Task 4: Deploy script

**Files:**
- Create: `scripts/deploy.js`
- Create: `test/deploy.test.js`

**Interfaces:**
- Produces: `deployRegistry()` (exported, async) returning a deployed contract instance. Running the script (`npx hardhat run scripts/deploy.js --network localhost`) writes `deployed_address.json` at the repo root: `{"address": "0x...", "abi": [...]}`.

- [ ] **Step 1: Write the failing test**

```javascript
const { deployRegistry } = require("../scripts/deploy");

it("deployRegistry deploys a usable contract", async function () {
  const registry = await deployRegistry();
  expect(await registry.getAddress()).to.match(/^0x[0-9a-fA-F]{40}$/);
});

it("deploying twice yields two different addresses", async function () {
  const first = await deployRegistry();
  const second = await deployRegistry();
  expect(await first.getAddress()).to.not.equal(await second.getAddress());
});
```

- [ ] **Step 2: Run test to verify it fails**

Run: `npx hardhat test`
Expected: FAIL — `scripts/deploy.js` does not exist yet.

- [ ] **Step 3: Implement `deployRegistry()` and the `main()` CLI path in `scripts/deploy.js`**

`deployRegistry()` calls `ethers.getContractFactory("PredictionRegistry")` then `.deploy()` and returns the instance. A `main()` guarded by `require.main === module` calls `deployRegistry()`, reads the compiled ABI from `artifacts/contracts/PredictionRegistry.sol/PredictionRegistry.json`, and writes (overwriting any existing file) `deployed_address.json` with the address and ABI.

- [ ] **Step 4: Run test to verify it passes**

Run: `npx hardhat test`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add scripts/deploy.js test/deploy.test.js
git commit -m "feat: add PredictionRegistry deploy script"
```

---

### Task 5: Python client — record_prediction with input validation

**Files:**
- Create: `src/blockchain_client.py`
- Test: `tests/test_blockchain_client.py`

**Interfaces:**
- Consumes: `deployed_address.json` (Task 4) for `contract_address`/`abi`.
- Produces: `record_prediction(stock: str, date: str, prediction: str, w3: Web3, contract_address: str, abi: list, account: str) -> dict` returning `{"tx_hash": str, "block_number": int}`. Raises `ValueError` if `prediction not in {"up", "down"}` or `date` does not match `^\d{4}-\d{2}-\d{2}$`, in both cases before any `w3` call.

- [ ] **Step 1: Write the failing tests**

```python
def test_record_prediction_rejects_invalid_prediction_value():
    mock_w3 = Mock()
    with pytest.raises(ValueError):
        record_prediction("AAPL", "2016-01-04", "sideways", mock_w3, "0x0", [], "0x0")
    mock_w3.eth.contract.assert_not_called()

def test_record_prediction_rejects_invalid_date_format():
    mock_w3 = Mock()
    with pytest.raises(ValueError):
        record_prediction("AAPL", "01-04-2016", "up", mock_w3, "0x0", [], "0x0")
    mock_w3.eth.contract.assert_not_called()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_blockchain_client.py -v`
Expected: FAIL — `src.blockchain_client` does not exist yet.

- [ ] **Step 3: Implement validation and the contract call in `src/blockchain_client.py`**

Validate `prediction` and `date` first and raise `ValueError` with a message naming the bad field. Then `contract = w3.eth.contract(address=contract_address, abi=abi)`, map `"up" -> True` / `"down" -> False`, send via `contract.functions.recordPrediction(stock, date, is_up).transact({"from": account})`, wait for the receipt with `w3.eth.wait_for_transaction_receipt(tx_hash)`, return `{"tx_hash": tx_hash.hex(), "block_number": receipt.blockNumber}`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_blockchain_client.py -v`
Expected: PASS

- [ ] **Step 5: Write the failing round-trip test against a real local node**

```python
def test_record_prediction_round_trip(local_hardhat_node, deployed_registry):
    w3, contract_address, abi, account = deployed_registry
    result = record_prediction("AAPL", "2016-01-04", "up", w3, contract_address, abi, account)
    receipt = w3.eth.get_transaction_receipt(result["tx_hash"])
    assert receipt.status == 1
```

(`local_hardhat_node` is a pytest fixture that starts `npx hardhat node` as a subprocess on a free port and tears it down at the end of the test; `deployed_registry` runs `scripts/deploy.js` against it and returns the connected `w3`, address, ABI, and a funded test account.)

- [ ] **Step 6: Run test to verify it fails, then passes once wired to the real node**

Run: `pytest tests/test_blockchain_client.py -v`
Expected: FAIL until the fixtures and transact call are correctly wired, then PASS.

- [ ] **Step 7: Commit**

```bash
git add src/blockchain_client.py tests/test_blockchain_client.py
git commit -m "feat: add record_prediction web3 client with input validation"
```

---

### Task 6: Python client — get_prediction + demo script

**Files:**
- Modify: `src/blockchain_client.py`
- Create: `scripts/demo_verify.py`
- Modify: `tests/test_blockchain_client.py`

**Interfaces:**
- Produces: `get_prediction(stock: str, date: str, w3: Web3, contract_address: str, abi: list) -> dict | None` returning `None` when unrecorded, else `{"stock": str, "date": str, "prediction": "up" | "down", "timestamp": int}`.

- [ ] **Step 1: Write the failing tests**

```python
def test_get_prediction_returns_none_when_not_recorded(local_hardhat_node, deployed_registry):
    w3, contract_address, abi, _ = deployed_registry
    assert get_prediction("AAPL", "2099-01-01", w3, contract_address, abi) is None

def test_get_prediction_returns_recorded_value(local_hardhat_node, deployed_registry):
    w3, contract_address, abi, account = deployed_registry
    record_prediction("AAPL", "2016-01-04", "up", w3, contract_address, abi, account)
    result = get_prediction("AAPL", "2016-01-04", w3, contract_address, abi)
    assert result == {"stock": "AAPL", "date": "2016-01-04", "prediction": "up", "timestamp": result["timestamp"]}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_blockchain_client.py -v`
Expected: FAIL — `get_prediction` does not exist yet.

- [ ] **Step 3: Implement `get_prediction` in `src/blockchain_client.py`**

Calls `contract.functions.getPrediction(stock, date).call()`, returns `None` when the first tuple element (`exists`) is `False`, otherwise maps `isUp` back to `"up"`/`"down"` and returns the dict with `timestamp`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_blockchain_client.py -v`
Expected: PASS

- [ ] **Step 5: Implement `scripts/demo_verify.py`**

CLI: `python scripts/demo_verify.py --stock AAPL --date 2016-01-04` — reads `deployed_address.json`, connects `Web3(Web3.HTTPProvider("http://127.0.0.1:8545"))`, calls `get_prediction`, and prints either the recorded prediction with its block timestamp, or `"Aucune prédiction enregistrée pour AAPL / 2016-01-04."` when `None`.

- [ ] **Step 6: Commit**

```bash
git add src/blockchain_client.py scripts/demo_verify.py tests/test_blockchain_client.py
git commit -m "feat: add get_prediction read path and demo verification script"
```
