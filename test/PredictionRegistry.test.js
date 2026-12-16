const { expect } = require("chai");
const { anyUint } = require("@nomicfoundation/hardhat-chai-matchers/withArgs");

describe("PredictionRegistry", function () {
  it("records a prediction and emits PredictionRecorded", async function () {
    const Registry = await ethers.getContractFactory("PredictionRegistry");
    const registry = await Registry.deploy();
    await expect(registry.recordPrediction("AAPL", "2016-01-04", true))
      .to.emit(registry, "PredictionRecorded")
      .withArgs("AAPL", "2016-01-04", true, anyUint);
  });

  it("reverts when recording the same stock/date twice", async function () {
    const Registry = await ethers.getContractFactory("PredictionRegistry");
    const registry = await Registry.deploy();
    await registry.recordPrediction("AAPL", "2016-01-04", true);
    await expect(
      registry.recordPrediction("AAPL", "2016-01-04", false)
    ).to.be.revertedWith("PredictionRegistry: already recorded");
  });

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

  it("does not collide two different (stock, date) pairs with the same concatenated bytes", async function () {
    const Registry = await ethers.getContractFactory("PredictionRegistry");
    const registry = await Registry.deploy();
    await registry.recordPrediction("AB", "CD", true);
    const [exists] = await registry.getPrediction("A", "BCD");
    expect(exists).to.equal(false);
  });

  it("reverts when a non-owner calls recordPrediction", async function () {
    const [, other] = await ethers.getSigners();
    const Registry = await ethers.getContractFactory("PredictionRegistry");
    const registry = await Registry.deploy();
    await expect(
      registry.connect(other).recordPrediction("AAPL", "2016-01-04", true)
    ).to.be.revertedWith("PredictionRegistry: not owner");
  });
});
