// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

contract PredictionRegistry {
    struct Prediction {
        bool isUp;
        uint256 timestamp;
        bool exists;
    }

    mapping(bytes32 => Prediction) private records;

    event PredictionRecorded(string stock, string date, bool isUp, uint256 timestamp);

    function _key(string calldata stock, string calldata date) private pure returns (bytes32) {
        return keccak256(abi.encodePacked(stock, date));
    }

    function recordPrediction(string calldata stock, string calldata date, bool isUp) external {
        bytes32 key = _key(stock, date);
        require(!records[key].exists, "PredictionRegistry: already recorded");
        records[key] = Prediction({isUp: isUp, timestamp: block.timestamp, exists: true});
        emit PredictionRecorded(stock, date, isUp, block.timestamp);
    }

    function getPrediction(string calldata stock, string calldata date)
        external
        view
        returns (bool exists, bool isUp, uint256 timestamp)
    {
        Prediction storage record = records[_key(stock, date)];
        return (record.exists, record.isUp, record.timestamp);
    }
}
