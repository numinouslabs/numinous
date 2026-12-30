// SPDX-License-Identifier: MIT
pragma solidity 0.8.24;

import {Accounts} from "./Accounts.sol";

abstract contract Markets is Accounts {
    enum State {
        None,
        Open,
        Posted,
        Flagged,
        Final,
        Voided
    }

    struct Consent {
        uint128 limit;
        uint64 seenVersion;
        uint64 validUntil;
        bytes32 sharesHash;
        bytes32 r;
        bytes32 s;
    }

    struct Lock {
        bytes32 hotkey;
        uint128 locked;
    }

    mapping(bytes16 market => State) public stateOf;
    mapping(bytes16 market => bool) public isPaused;
    mapping(bytes16 market => uint64) public marketUnpausedAt;
    mapping(bytes16 market => uint256) public poolOf;
    mapping(bytes16 market => uint64) public openedAt;
    uint256 public constant HOUSE_RESERVE = 1e9;

    uint128 public maxSubsidy;
    uint256 public dailyCap;
    mapping(uint256 day => uint256) public subsidisedOn;
    mapping(uint256 day => uint256) public gainedOn;
    mapping(uint256 day => uint256) public lostOn;
    uint64 public tradesPosted;
    bytes32 public tradesHash;

    event MarketOpened(bytes16 indexed market, uint256 subsidy);
    event LockShort(bytes32 indexed hotkey, uint256 missing);
    event LockIgnored(bytes32 indexed hotkey, uint256 asked);
    event TradesPosted(uint64 number, bytes32 hash);
    event MarketPaused(bytes16 indexed market, address indexed by);
    event MarketUnpaused(bytes16 indexed market);
    event MaxSubsidySet(uint128 subsidy);
    event DailyCapSet(uint256 cap);

    error MarketExists();
    error MarketNotOpen();
    error MarketIsPaused();
    error HouseShort();
    error AboveTheMaxSubsidy();
    error AboveTheDailyCap();
    error TradesOutOfOrder();

    constructor(uint128 maxSubsidy_, uint256 dailyCap_) {
        maxSubsidy = maxSubsidy_;
        dailyCap = dailyCap_;
    }

    modifier whenMarketRuns(bytes16 market) {
        if (paused) revert IsPaused();
        if (isPaused[market]) revert MarketIsPaused();
        _;
    }

    function house() public view returns (uint256) {
        return _held() - owed;
    }

    function tradeMessage(bytes16 market, Consent calldata consent) public view returns (bytes32) {
        return sha256(
            abi.encodePacked(
                "numinous vault trade",
                block.chainid,
                address(this),
                market,
                consent.seenVersion,
                consent.validUntil,
                consent.sharesHash,
                consent.limit
            )
        );
    }

    function setMaxSubsidy(uint128 subsidy) external onlyOwner {
        maxSubsidy = subsidy;
        emit MaxSubsidySet(subsidy);
    }

    function setDailyCap(uint256 cap) external onlyOwner {
        dailyCap = cap;
        emit DailyCapSet(cap);
    }

    function setTradesPosted(uint64 number, bytes32 hash) external onlyOwner {
        tradesPosted = number;
        tradesHash = hash;
        emit TradesPosted(number, hash);
    }

    function pauseMarket(bytes16 market) external onlyPauser {
        isPaused[market] = true;
        emit MarketPaused(market, msg.sender);
    }

    function unpauseMarket(bytes16 market) external onlyOwner {
        isPaused[market] = false;
        marketUnpausedAt[market] = uint64(block.timestamp);
        emit MarketUnpaused(market);
    }

    function openMarket(bytes16 market, uint128 subsidy) external onlySettler whenNotPaused {
        if (stateOf[market] != State.None) revert MarketExists();
        if (subsidy > maxSubsidy) revert AboveTheMaxSubsidy();
        if (subsidy + HOUSE_RESERVE > house()) revert HouseShort();
        _countTowardsTheDailyCap(subsidisedOn, subsidy);
        stateOf[market] = State.Open;
        openedAt[market] = uint64(block.timestamp);
        poolOf[market] = subsidy;
        owed += subsidy;
        emit MarketOpened(market, subsidy);
    }

    function postLocks(uint64 until, uint64 tradesNumber, bytes32 tradesHash_, Lock[] calldata locks)
        external
        onlySettler
    {
        if (tradesNumber < tradesPosted) revert TradesOutOfOrder();
        for (uint256 index = 0; index < locks.length; index++) {
            _lock(locks[index]);
        }
        tradesPosted = tradesNumber;
        tradesHash = tradesHash_;
        _stampLocks(until);
        emit TradesPosted(tradesNumber, tradesHash_);
    }

    function _lock(Lock calldata lock) private {
        Balance memory balance = balanceOf[lock.hotkey];
        uint96 has = balance.free + balance.locked;
        uint96 locked;
        if (_exited(balance)) {
            if (lock.locked > 0) emit LockIgnored(lock.hotkey, lock.locked);
        } else {
            locked = lock.locked < has ? uint96(lock.locked) : has;
            if (lock.locked > has) emit LockShort(lock.hotkey, lock.locked - has);
        }
        balanceOf[lock.hotkey] = Balance(has - locked, locked, balance.exitAt);
    }

    function _countTowardsTheDailyCap(mapping(uint256 day => uint256) storage movedOn, uint256 amount) internal {
        uint256 day = block.timestamp / 1 days;
        movedOn[day] += amount;
        if (movedOn[day] > dailyCap) revert AboveTheDailyCap();
    }
}
