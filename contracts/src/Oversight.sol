// SPDX-License-Identifier: MIT
pragma solidity 0.8.24;

import {METAGRAPH} from "./Precompiles.sol";
import {Results} from "./Results.sol";

abstract contract Oversight is Results {
    uint64 public constant ABANDONED_AFTER = 90 days;

    mapping(bytes16 market => uint64) public flaggedAt;

    event Flagged(bytes16 indexed market, address indexed by, bytes32 computed);
    event Confirmed(bytes16 indexed market);
    event Voided(bytes16 indexed market, uint256 subsidy);

    error NotAValidator();
    error SameAsPosted();
    error AlreadyDecided();
    error NotFlagged();
    error AlreadyOver();
    error WaitIsOver();
    error NotAbandoned();

    function flag(bytes16 market, uint16 uid, bytes32 computed) external {
        if (stateOf[market] != State.Posted) revert NotPosted();
        if (msg.sender != owner) {
            if (resultOf[market].decided) revert AlreadyDecided();
            if (block.timestamp >= resultOf[market].payableAt && !paused && !isPaused[market]) revert WaitIsOver();
            if (computed == resultOf[market].hash) revert SameAsPosted();
            if (!_isValidator(uid)) revert NotAValidator();
        }
        stateOf[market] = State.Flagged;
        flaggedAt[market] = uint64(block.timestamp);
        emit Flagged(market, msg.sender, computed);
    }

    function confirm(bytes16 market) external onlyOwner {
        if (stateOf[market] != State.Flagged) revert NotFlagged();
        stateOf[market] = State.Posted;
        resultOf[market].decided = true;
        if (resultOf[market].payableAt < block.timestamp) resultOf[market].payableAt = uint64(block.timestamp);
        emit Confirmed(market);
    }

    function correct(bytes16 market, Payout[] calldata payouts, Consent[] calldata consents) external onlyOwner {
        if (stateOf[market] != State.Flagged) revert NotFlagged();
        _post(market, payouts, consents, true);
    }

    function void(bytes16 market) external onlyOwner {
        _void(market);
    }

    function voidAbandoned(bytes16 market) external {
        State state = stateOf[market];
        if (state != State.Open && state != State.Flagged) revert NotAbandoned();
        uint64 waitingSince = state == State.Open ? openedAt[market] : flaggedAt[market];
        if (block.timestamp < waitingSince + ABANDONED_AFTER) revert NotAbandoned();
        _void(market);
    }

    function _void(bytes16 market) private {
        State state = stateOf[market];
        if (state != State.Open && state != State.Posted && state != State.Flagged) revert AlreadyOver();
        uint256 subsidy = poolOf[market];
        stateOf[market] = State.Voided;
        poolOf[market] = 0;
        owed -= subsidy;
        emit Voided(market, subsidy);
    }

    function _isValidator(uint16 uid) private view returns (bool) {
        return METAGRAPH.getValidatorStatus(netuid, uid) && walletOf[METAGRAPH.getHotkey(netuid, uid)] == msg.sender;
    }
}
