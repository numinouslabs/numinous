// SPDX-License-Identifier: MIT
pragma solidity 0.8.24;

import {Markets} from "./Markets.sol";
import {SR25519, STAKING} from "./Precompiles.sol";

abstract contract Results is Markets {
    struct Payout {
        bytes32 hotkey;
        int128 amount;
    }

    struct Result {
        bytes32 hash;
        uint64 payableAt;
        bool decided;
    }

    uint64 public constant SHORTEST_RESULT_WAIT = 12 hours;
    uint64 public constant LONGEST_RESULT_WAIT = 14 days;
    uint256 public constant MOST_PAYOUTS = 256;
    uint64 public constant SHORT_RESULT_WAIT = 30 days;

    uint64 public resultWait;
    mapping(bytes16 market => Result) public resultOf;
    uint256 public toBurn;

    event ResultPosted(bytes16 indexed market, Payout[] payouts);
    event Finished(bytes16 indexed market, uint256 left);
    event Paid(bytes16 indexed market, bytes32 indexed hotkey, int256 amount);
    event LossShort(bytes16 indexed market, bytes32 indexed hotkey, uint256 missing);
    event Burned(uint256 amount);
    event ResultWaitSet(uint64 wait);

    error PayoutsOutOfOrder();
    error AboveTheSignedLimit();
    error LossNotSigned();
    error GainsAbovePool();
    error LossesNotCollected();
    error NotPosted();
    error WaitNotOver();
    error NotThePostedResult();
    error NothingToBurn();
    error TooManyPayouts();

    constructor(uint64 resultWait_) {
        _setResultWait(resultWait_);
    }

    function setResultWait(uint64 wait) external onlyOwner {
        _setResultWait(wait);
    }

    function postResult(bytes16 market, Payout[] calldata payouts, Consent[] calldata consents)
        external
        onlySettler
        whenMarketRuns(market)
    {
        if (stateOf[market] != State.Open) revert MarketNotOpen();
        (uint256 gains, uint256 losses) = _post(market, payouts, consents, false);
        _countTowardsTheDailyCap(gainedOn, gains);
        _countTowardsTheDailyCap(lostOn, losses);
    }

    function finish(bytes16 market, Payout[] calldata payouts) external whenMarketRuns(market) {
        Result memory posted = resultOf[market];
        if (stateOf[market] != State.Posted) revert NotPosted();
        if (block.timestamp < posted.payableAt) revert WaitNotOver();
        if (keccak256(abi.encode(payouts)) != posted.hash) revert NotThePostedResult();
        stateOf[market] = State.Final;
        uint256 gains;
        uint256 collected = poolOf[market];
        for (uint256 index = 0; index < payouts.length; index++) {
            Payout calldata payout = payouts[index];
            if (payout.amount >= 0) {
                gains += uint256(int256(payout.amount));
            } else {
                collected += _collect(market, payout.hotkey, uint256(-int256(payout.amount)));
            }
        }
        if (gains > collected && block.timestamp < _couldBePaidSince(market, posted.payableAt) + SHORT_RESULT_WAIT) {
            revert LossesNotCollected();
        }
        uint256 paid;
        for (uint256 index = 0; index < payouts.length; index++) {
            Payout calldata payout = payouts[index];
            if (payout.amount < 0) continue;
            uint256 gain = uint256(int256(payout.amount));
            if (gains > collected) gain = gain * collected / gains;
            balanceOf[payout.hotkey].free += _amount(gain);
            paid += gain;
            emit Paid(market, payout.hotkey, int256(gain));
        }
        uint256 left = collected - paid;
        poolOf[market] = 0;
        toBurn += left;
        emit Finished(market, left);
    }

    function burn() external {
        uint256 amount = toBurn;
        if (amount == 0) revert NothingToBurn();
        toBurn = 0;
        owed -= amount;
        STAKING.burnAlpha(vaultHotkey, amount, netuid);
        if (owed > _held()) revert OwedAboveHeld();
        emit Burned(amount);
    }

    function _post(bytes16 market, Payout[] calldata payouts, Consent[] calldata consents, bool decided)
        internal
        returns (uint256 gains, uint256 losses)
    {
        if (payouts.length > MOST_PAYOUTS) revert TooManyPayouts();
        (gains, losses) = _signedTotals(market, payouts, consents);
        if (gains > poolOf[market] + losses) revert GainsAbovePool();
        stateOf[market] = State.Posted;
        resultOf[market] = Result(keccak256(abi.encode(payouts)), uint64(block.timestamp) + resultWait, decided);
        emit ResultPosted(market, payouts);
    }

    function _couldBePaidSince(bytes16 market, uint64 payableAt) private view returns (uint256 since) {
        since = payableAt;
        if (unpausedAt > since) since = unpausedAt;
        if (marketUnpausedAt[market] > since) since = marketUnpausedAt[market];
    }

    function _setResultWait(uint64 wait) private {
        if (wait < SHORTEST_RESULT_WAIT || wait > LONGEST_RESULT_WAIT) revert OutOfBounds();
        resultWait = wait;
        emit ResultWaitSet(wait);
    }

    function _signedTotals(bytes16 market, Payout[] calldata payouts, Consent[] calldata consents)
        private
        view
        returns (uint256 gains, uint256 losses)
    {
        bytes32 previous;
        uint256 signed;
        for (uint256 index = 0; index < payouts.length; index++) {
            Payout calldata payout = payouts[index];
            if (index > 0 && payout.hotkey <= previous) revert PayoutsOutOfOrder();
            previous = payout.hotkey;
            if (payout.amount >= 0) {
                gains += uint256(int256(payout.amount));
            } else {
                uint256 loss = uint256(-int256(payout.amount));
                if (signed == consents.length) revert LossNotSigned();
                Consent calldata consent = consents[signed++];
                if (loss > consent.limit) revert AboveTheSignedLimit();
                if (!SR25519.verify(tradeMessage(market, consent), payout.hotkey, consent.r, consent.s)) {
                    revert NotSignedByTheHotkey();
                }
                losses += loss;
            }
        }
        if (signed != consents.length) revert LossNotSigned();
    }

    function _collect(bytes16 market, bytes32 hotkey, uint256 loss) private returns (uint256 taken) {
        Balance memory balance = balanceOf[hotkey];
        uint96 fromLocked = loss < balance.locked ? uint96(loss) : balance.locked;
        uint256 rest = loss - fromLocked;
        uint96 fromFree = rest < balance.free ? uint96(rest) : balance.free;
        taken = uint256(fromLocked) + fromFree;
        balanceOf[hotkey] = Balance(balance.free - fromFree, balance.locked - fromLocked, balance.exitAt);
        if (taken < loss) emit LossShort(market, hotkey, loss - taken);
        emit Paid(market, hotkey, -int256(taken));
    }
}
