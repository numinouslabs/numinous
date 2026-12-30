// SPDX-License-Identifier: MIT
pragma solidity 0.8.24;

interface IStaking {
    function transferStakeFrom(
        address source,
        address destination,
        bytes32 hotkey,
        uint256 originNetuid,
        uint256 destinationNetuid,
        uint256 amount
    ) external;

    function transferStake(
        bytes32 destinationColdkey,
        bytes32 hotkey,
        uint256 originNetuid,
        uint256 destinationNetuid,
        uint256 amount
    ) external payable;

    function burnAlpha(bytes32 hotkey, uint256 amount, uint256 netuid) external payable;

    function getStake(bytes32 hotkey, bytes32 coldkey, uint256 netuid) external view returns (uint256);
}

interface IAddressMapping {
    function addressMapping(address target) external view returns (bytes32);
}

interface IMetagraph {
    function getHotkey(uint16 netuid, uint16 uid) external view returns (bytes32);

    function getValidatorStatus(uint16 netuid, uint16 uid) external view returns (bool);
}

interface INeuron {
    function burnedRegister(uint16 netuid, bytes32 hotkey) external payable;
}

interface ISr25519Verify {
    function verify(bytes32 message, bytes32 publicKey, bytes32 r, bytes32 s) external pure returns (bool);
}

IMetagraph constant METAGRAPH = IMetagraph(0x0000000000000000000000000000000000000802);
INeuron constant NEURON = INeuron(0x0000000000000000000000000000000000000804);
IStaking constant STAKING = IStaking(0x0000000000000000000000000000000000000805);
IAddressMapping constant ADDRESS_MAPPING = IAddressMapping(0x000000000000000000000000000000000000080C);
ISr25519Verify constant SR25519 = ISr25519Verify(0x0000000000000000000000000000000000000403);
