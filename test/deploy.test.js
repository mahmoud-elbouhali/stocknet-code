const { expect } = require("chai");
const { deployRegistry } = require("../scripts/deploy");

describe("deployRegistry", function () {
  it("deployRegistry deploys a usable contract", async function () {
    const registry = await deployRegistry();
    expect(await registry.getAddress()).to.match(/^0x[0-9a-fA-F]{40}$/);
  });

  it("deploying twice yields two different addresses", async function () {
    const first = await deployRegistry();
    const second = await deployRegistry();
    expect(await first.getAddress()).to.not.equal(await second.getAddress());
  });
});
