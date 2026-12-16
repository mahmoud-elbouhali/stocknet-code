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
});
