// SPDX-License-Identifier: MIT
pragma solidity 0.8.24;

abstract contract Roles {
    address public owner;
    address public offeredOwner;
    address public settler;
    address public pauser;
    bool public paused;
    uint64 public unpausedAt;

    event OwnershipOffered(address indexed to);
    event OwnerChanged(address indexed owner);
    event SettlerChanged(address indexed settler);
    event PauserChanged(address indexed pauser);
    event Paused(address indexed by);
    event Unpaused();

    error NotTheOwner();
    error NotTheSettler();
    error NotThePauser();
    error OwnershipNotOffered();
    error IsPaused();

    modifier onlyOwner() {
        if (msg.sender != owner) revert NotTheOwner();
        _;
    }

    modifier onlySettler() {
        if (msg.sender != settler) revert NotTheSettler();
        _;
    }

    modifier onlyPauser() {
        if (msg.sender != pauser && msg.sender != owner) revert NotThePauser();
        _;
    }

    modifier whenNotPaused() {
        if (paused) revert IsPaused();
        _;
    }

    constructor(address owner_, address settler_, address pauser_) {
        owner = owner_;
        settler = settler_;
        pauser = pauser_;
    }

    function offerOwnership(address to) external onlyOwner {
        offeredOwner = to;
        emit OwnershipOffered(to);
    }

    function acceptOwnership() external {
        if (msg.sender != offeredOwner) revert OwnershipNotOffered();
        delete offeredOwner;
        owner = msg.sender;
        emit OwnerChanged(msg.sender);
    }

    function setSettler(address settler_) external onlyOwner {
        settler = settler_;
        emit SettlerChanged(settler_);
    }

    function setPauser(address pauser_) external onlyOwner {
        pauser = pauser_;
        emit PauserChanged(pauser_);
    }

    function pause() external onlyPauser {
        paused = true;
        emit Paused(msg.sender);
    }

    function unpause() external onlyOwner {
        paused = false;
        unpausedAt = uint64(block.timestamp);
        emit Unpaused();
    }
}
