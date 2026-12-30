// SPDX-License-Identifier: MIT
pragma solidity 0.8.24;

contract AddressMappingMock {
    function addressMapping(address target) public pure returns (bytes32) {
        return keccak256(abi.encode("coldkey of", target));
    }
}

contract MetagraphMock {
    mapping(uint16 uid => bytes32) public getHotkeyOf;
    mapping(uint16 uid => bool) public permitOf;

    function register(uint16 uid, bytes32 hotkey, bool validator) external {
        getHotkeyOf[uid] = hotkey;
        permitOf[uid] = validator;
    }

    function getHotkey(uint16, uint16 uid) external view returns (bytes32) {
        return getHotkeyOf[uid];
    }

    function getValidatorStatus(uint16, uint16 uid) external view returns (bool) {
        return permitOf[uid];
    }
}

contract NeuronMock {
    mapping(uint16 netuid => mapping(bytes32 hotkey => address)) public registeredBy;

    function burnedRegister(uint16 netuid, bytes32 hotkey) external payable {
        registeredBy[netuid][hotkey] = msg.sender;
    }
}

contract Sr25519Mock {
    mapping(bytes32 => bool) private signed;

    function sign(bytes32 message, bytes32 publicKey, bytes32 r, bytes32 s) external {
        signed[keccak256(abi.encode(message, publicKey, r, s))] = true;
    }

    function verify(bytes32 message, bytes32 publicKey, bytes32 r, bytes32 s) external view returns (bool) {
        return signed[keccak256(abi.encode(message, publicKey, r, s))];
    }
}

contract StakingMock {
    AddressMappingMock private constant MAPPING = AddressMappingMock(0x000000000000000000000000000000000000080C);

    mapping(bytes32 coldkey => mapping(bytes32 hotkey => uint256)) public stake;
    mapping(address owner => mapping(address spender => uint256)) public allowance;
    uint256 public lostPerTransfer;
    uint256 public extraTakenPerTransfer;
    uint256 public smallestTransfer;

    error BelowTheChainMinimum();

    function give(address to, bytes32 hotkey, uint256 amount) external {
        stake[MAPPING.addressMapping(to)][hotkey] += amount;
    }

    function loseOnEachTransfer(uint256 units) external {
        lostPerTransfer = units;
    }

    function takeExtraOnEachTransfer(uint256 units) external {
        extraTakenPerTransfer = units;
    }

    function refuseTransfersBelow(uint256 units) external {
        smallestTransfer = units;
    }

    function approve(address spender, uint256, uint256 amount) external {
        allowance[msg.sender][spender] = amount;
    }

    function transferStakeFrom(address source, address destination, bytes32 hotkey, uint256, uint256, uint256 amount)
        external
    {
        allowance[source][msg.sender] -= amount;
        stake[MAPPING.addressMapping(source)][hotkey] -= amount;
        stake[MAPPING.addressMapping(destination)][hotkey] += amount - lostPerTransfer;
    }

    function transferStake(bytes32 destinationColdkey, bytes32 hotkey, uint256, uint256, uint256 amount)
        external
        payable
    {
        if (amount < smallestTransfer) revert BelowTheChainMinimum();
        stake[MAPPING.addressMapping(msg.sender)][hotkey] -= amount + extraTakenPerTransfer;
        stake[destinationColdkey][hotkey] += amount - lostPerTransfer;
    }

    function burnAlpha(bytes32 hotkey, uint256 amount, uint256) external payable {
        stake[MAPPING.addressMapping(msg.sender)][hotkey] -= amount;
    }

    function getStake(bytes32 hotkey, bytes32 coldkey, uint256) external view returns (uint256) {
        return stake[coldkey][hotkey];
    }
}
