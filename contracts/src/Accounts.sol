// SPDX-License-Identifier: MIT
pragma solidity 0.8.24;

import {ADDRESS_MAPPING, NEURON, SR25519, STAKING} from "./Precompiles.sol";
import {Roles} from "./Roles.sol";

abstract contract Accounts is Roles {
    struct Balance {
        uint96 free;
        uint96 locked;
        uint64 exitAt;
    }

    struct Withdrawal {
        uint128 amount;
        uint64 requestedAt;
        uint64 readyAt;
    }

    uint64 public constant ESCAPE_AFTER = 7 days;
    uint64 public constant WITHDRAWAL_EXPIRES_AFTER = 14 days;
    uint64 public constant EXIT_AFTER = 90 days;
    uint64 public constant SHORTEST_WITHDRAWAL_DELAY = 1 hours;
    uint128 public constant LARGEST_MINIMUM_WITHDRAWAL = 100e9;

    uint16 public immutable netuid;
    bytes32 public immutable vaultHotkey;
    bytes32 public immutable vaultColdkey;
    uint64 public withdrawalDelay;
    uint128 public minimumWithdrawal;
    uint256 public holdingLimit;

    mapping(bytes32 hotkey => address) public walletOf;
    mapping(bytes32 hotkey => address) public offeredTo;
    mapping(bytes32 hotkey => Balance) internal balanceOf;
    mapping(bytes32 hotkey => Withdrawal) public withdrawalOf;
    uint256 public owed;
    uint64 public locksPostedUntil;

    event Linked(bytes32 indexed hotkey, address indexed wallet);
    event AccountOffered(bytes32 indexed hotkey, address indexed to);
    event Deposited(bytes32 indexed hotkey, uint256 amount);
    event WithdrawalRequested(bytes32 indexed hotkey, uint256 amount);
    event WithdrawalCancelled(bytes32 indexed hotkey);
    event Withdrawn(bytes32 indexed hotkey, address indexed wallet, uint256 amount);
    event LocksPosted(uint64 until);
    event ExitRequested(bytes32 indexed hotkey, uint64 at);
    event ExitCancelled(bytes32 indexed hotkey);
    event Exited(bytes32 indexed hotkey, uint256 unlocked);
    event WithdrawalDelaySet(uint64 delay);
    event MinimumWithdrawalSet(uint128 minimum);
    event HoldingLimitSet(uint256 limit);
    event Registered(bytes32 indexed hotkey);

    error NotTheWallet();
    error AlreadyLinked();
    error NotSignedByTheHotkey();
    error NotOffered();
    error NothingArrived();
    error WithdrawalPending();
    error BelowTheMinimum();
    error AboveTheFreeBalance();
    error NoWithdrawal();
    error WithdrawalNotReady();
    error StampOutOfOrder();
    error OwedAboveHeld();
    error AboveTheHoldingLimit();
    error OutOfBounds();
    error NothingFree();
    error ExitAlreadyRequested();
    error ExitNotReady();

    modifier onlyWallet(bytes32 hotkey) {
        if (msg.sender != walletOf[hotkey]) revert NotTheWallet();
        _;
    }

    constructor(uint16 netuid_, uint64 withdrawalDelay_, uint128 minimumWithdrawal_, uint256 holdingLimit_) {
        netuid = netuid_;
        vaultHotkey = sha256(
            abi.encodePacked("numinous vault hotkey", block.chainid, address(this), blockhash(block.number - 1))
        );
        vaultColdkey = ADDRESS_MAPPING.addressMapping(address(this));
        _setWithdrawalDelay(withdrawalDelay_);
        _setMinimumWithdrawal(minimumWithdrawal_);
        holdingLimit = holdingLimit_;
        _register();
    }

    receive() external payable {}

    function free(bytes32 hotkey) public view returns (uint256) {
        return balanceOf[hotkey].free;
    }

    function locked(bytes32 hotkey) public view returns (uint256) {
        return balanceOf[hotkey].locked;
    }

    function exitAt(bytes32 hotkey) public view returns (uint64) {
        return balanceOf[hotkey].exitAt;
    }

    function register() external onlyOwner {
        _register();
    }

    function setWithdrawalDelay(uint64 delay) external onlyOwner {
        _setWithdrawalDelay(delay);
    }

    function setMinimumWithdrawal(uint128 minimum) external onlyOwner {
        _setMinimumWithdrawal(minimum);
    }

    function setHoldingLimit(uint256 limit) external onlyOwner {
        holdingLimit = limit;
        emit HoldingLimitSet(limit);
    }

    function linkMessage(bytes32 hotkey, address wallet) public view returns (bytes32) {
        return sha256(abi.encodePacked("numinous vault link", block.chainid, address(this), hotkey, wallet));
    }

    function link(bytes32 hotkey, bytes32 r, bytes32 s) external {
        if (walletOf[hotkey] != address(0)) revert AlreadyLinked();
        if (hotkey == bytes32(0) || !SR25519.verify(linkMessage(hotkey, msg.sender), hotkey, r, s)) {
            revert NotSignedByTheHotkey();
        }
        walletOf[hotkey] = msg.sender;
        emit Linked(hotkey, msg.sender);
    }

    function offerAccount(bytes32 hotkey, address to) external onlyWallet(hotkey) {
        offeredTo[hotkey] = to;
        emit AccountOffered(hotkey, to);
    }

    function acceptAccount(bytes32 hotkey) external {
        if (msg.sender != offeredTo[hotkey]) revert NotOffered();
        delete offeredTo[hotkey];
        walletOf[hotkey] = msg.sender;
        emit Linked(hotkey, msg.sender);
    }

    function deposit(bytes32 hotkey, uint256 amount) external onlyWallet(hotkey) whenNotPaused {
        uint256 held = _held();
        STAKING.transferStakeFrom(msg.sender, address(this), vaultHotkey, netuid, netuid, amount);
        uint256 arrived = _held() - held;
        if (arrived == 0) revert NothingArrived();
        if (held + arrived > holdingLimit) revert AboveTheHoldingLimit();
        balanceOf[hotkey].free += _amount(arrived);
        owed += arrived;
        emit Deposited(hotkey, arrived);
    }

    function requestWithdrawal(bytes32 hotkey, uint128 amount) external onlyWallet(hotkey) {
        if (withdrawalOf[hotkey].amount != 0) revert WithdrawalPending();
        uint96 available = balanceOf[hotkey].free;
        if (amount == 0 || (amount < minimumWithdrawal && amount != available)) revert BelowTheMinimum();
        if (amount > available) revert AboveTheFreeBalance();
        withdrawalOf[hotkey] = Withdrawal(amount, uint64(block.timestamp), uint64(block.timestamp) + withdrawalDelay);
        emit WithdrawalRequested(hotkey, amount);
    }

    function cancelWithdrawal(bytes32 hotkey) external onlyWallet(hotkey) {
        if (withdrawalOf[hotkey].amount == 0) revert NoWithdrawal();
        delete withdrawalOf[hotkey];
        emit WithdrawalCancelled(hotkey);
    }

    function withdraw(bytes32 hotkey) external onlyWallet(hotkey) {
        Withdrawal memory requested = withdrawalOf[hotkey];
        if (requested.amount == 0) revert NoWithdrawal();
        if (!_ready(requested)) revert WithdrawalNotReady();
        uint96 available = balanceOf[hotkey].free;
        uint96 paid = requested.amount < available ? uint96(requested.amount) : available;
        if (paid == 0) revert NothingFree();
        delete withdrawalOf[hotkey];
        balanceOf[hotkey].free = available - paid;
        owed -= paid;
        STAKING.transferStake(ADDRESS_MAPPING.addressMapping(msg.sender), vaultHotkey, netuid, netuid, paid);
        if (owed > _held()) revert OwedAboveHeld();
        emit Withdrawn(hotkey, msg.sender, paid);
    }

    function requestExit(bytes32 hotkey) external onlyWallet(hotkey) {
        if (balanceOf[hotkey].exitAt != 0) revert ExitAlreadyRequested();
        uint64 at = uint64(block.timestamp) + EXIT_AFTER;
        balanceOf[hotkey].exitAt = at;
        emit ExitRequested(hotkey, at);
    }

    function cancelExit(bytes32 hotkey) external onlyWallet(hotkey) {
        balanceOf[hotkey].exitAt = 0;
        emit ExitCancelled(hotkey);
    }

    function exit(bytes32 hotkey) external {
        Balance memory balance = balanceOf[hotkey];
        if (!_exited(balance)) revert ExitNotReady();
        balanceOf[hotkey] = Balance(balance.free + balance.locked, 0, balance.exitAt);
        emit Exited(hotkey, balance.locked);
    }

    function _exited(Balance memory balance) internal view returns (bool) {
        return balance.exitAt != 0 && block.timestamp >= balance.exitAt;
    }

    function _ready(Withdrawal memory requested) private view returns (bool) {
        if (block.timestamp > requested.requestedAt + WITHDRAWAL_EXPIRES_AFTER) return false;
        bool locksPostedPast = locksPostedUntil > requested.requestedAt;
        bool delayPassed = block.timestamp >= requested.readyAt;
        return (locksPostedPast && delayPassed) || block.timestamp >= requested.requestedAt + ESCAPE_AFTER;
    }

    function _register() private {
        NEURON.burnedRegister(netuid, vaultHotkey);
        emit Registered(vaultHotkey);
    }

    function _setMinimumWithdrawal(uint128 minimum) private {
        if (minimum == 0 || minimum > LARGEST_MINIMUM_WITHDRAWAL) revert OutOfBounds();
        minimumWithdrawal = minimum;
        emit MinimumWithdrawalSet(minimum);
    }

    function _setWithdrawalDelay(uint64 delay) private {
        if (delay < SHORTEST_WITHDRAWAL_DELAY || delay > ESCAPE_AFTER) revert OutOfBounds();
        withdrawalDelay = delay;
        emit WithdrawalDelaySet(delay);
    }

    function _held() internal view returns (uint256) {
        return STAKING.getStake(vaultHotkey, vaultColdkey, netuid);
    }

    function _stampLocks(uint64 until) internal {
        if (until < locksPostedUntil || until > block.timestamp) revert StampOutOfOrder();
        locksPostedUntil = until;
        emit LocksPosted(until);
    }

    function _amount(uint256 units) internal pure returns (uint96) {
        if (units > type(uint96).max) revert OutOfBounds();
        return uint96(units);
    }
}
