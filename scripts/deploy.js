const fs = require("fs");
const path = require("path");
const { ethers } = require("hardhat");

async function deployRegistry() {
  const Registry = await ethers.getContractFactory("PredictionRegistry");
  const registry = await Registry.deploy();
  await registry.waitForDeployment();
  return registry;
}

async function main() {
  const registry = await deployRegistry();
  const address = await registry.getAddress();

  const artifactPath = path.join(
    __dirname,
    "..",
    "artifacts",
    "contracts",
    "PredictionRegistry.sol",
    "PredictionRegistry.json"
  );
  const artifact = JSON.parse(fs.readFileSync(artifactPath, "utf8"));

  const outPath = process.env.DEPLOYED_ADDRESS_PATH || path.join(__dirname, "..", "deployed_address.json");
  fs.writeFileSync(outPath, JSON.stringify({ address, abi: artifact.abi }, null, 2));
  console.log(`PredictionRegistry deployed to ${address}`);
}

module.exports = { deployRegistry };

if (require.main === module) {
  main().catch((error) => {
    console.error(error);
    process.exitCode = 1;
  });
}
