// SPDX-License-Identifier: MIT
pragma solidity 0.8.24;

import {Accounts} from "../src/Accounts.sol";
import {Markets} from "../src/Markets.sol";
import {Results} from "../src/Results.sol";
import {Vault} from "../src/Vault.sol";
import {ChainTest} from "./ChainTest.sol";

contract Actions is ChainTest {
    uint256 constant MINERS = 4;
    uint256 constant MARKETS = 6;
    bytes32 constant VALIDATOR = bytes32(uint256(99));
    uint16 constant VALIDATOR_UID = 38;

    Vault public vault;
    bytes32[] public hotkeys;
    address[] wallets;
    bytes16[] public markets;
    address validatorWallet = makeAddr("validator wallet");
    mapping(bytes16 market => Results.Payout[]) posted;
    Markets.Consent[] signed;
    mapping(string action => uint256) public done;

    constructor() {
        _startChain();
        vault = _newVault();
        staking.give(address(vault), vaultHotkey, 1_000e9);
        for (uint256 index = 0; index < MINERS; index++) {
            hotkeys.push(bytes32(index + 1));
            wallets.push(makeAddr(string(abi.encode("wallet", index))));
            _link(vault, hotkeys[index], wallets[index]);
        }
        _link(vault, VALIDATOR, validatorWallet);
        metagraph.register(VALIDATOR_UID, VALIDATOR, true);
    }

    function deposit(uint256 miner, uint256 amount) external {
        miner = bound(miner, 0, MINERS - 1);
        _deposit(vault, hotkeys[miner], wallets[miner], bound(amount, 1, 500e9));
        done["deposit"]++;
    }

    function openMarket(uint128 subsidy) external {
        uint256 spare = vault.house();
        if (markets.length == MARKETS || spare <= vault.HOUSE_RESERVE()) return;
        bytes16 market = bytes16(keccak256(abi.encode("market", markets.length)));
        subsidy = uint128(bound(subsidy, 0, spare - vault.HOUSE_RESERVE()));
        vm.prank(settler);
        vault.openMarket(market, subsidy);
        markets.push(market);
        done["openMarket"]++;
    }

    function lock(uint256 miner, uint128 locked) external {
        _lock(vault, hotkeys[bound(miner, 0, MINERS - 1)], uint128(bound(locked, 0, 600e9)));
        done["lock"]++;
    }

    function exitAfterNinetyDays(uint256 miner) external {
        miner = bound(miner, 0, MINERS - 1);
        if (vault.exitAt(hotkeys[miner]) == 0) {
            vm.prank(wallets[miner]);
            vault.requestExit(hotkeys[miner]);
        }
        vm.warp(block.timestamp + 90 days);
        vault.exit(hotkeys[miner]);
        done["exit"]++;
    }

    function cancelExit(uint256 miner) external {
        miner = bound(miner, 0, MINERS - 1);
        vm.prank(wallets[miner]);
        vault.cancelExit(hotkeys[miner]);
        done["cancelExit"]++;
    }

    function requestWithdrawal(uint256 miner, uint128 amount) external {
        miner = bound(miner, 0, MINERS - 1);
        uint256 available = vault.free(hotkeys[miner]);
        (uint128 pending,,) = vault.withdrawalOf(hotkeys[miner]);
        if (pending != 0 || available < MINIMUM) return;
        vm.prank(wallets[miner]);
        vault.requestWithdrawal(hotkeys[miner], uint128(bound(amount, MINIMUM, available)));
        done["requestWithdrawal"]++;
    }

    function withdrawAfterTheDelay(uint256 miner, uint8 lost, uint8 extraTaken) external {
        vm.warp(block.timestamp + DELAY);
        _stamp(vault, uint64(block.timestamp));
        _withdraw(bound(miner, 0, MINERS - 1), lost, extraTaken, "withdrawAfterTheDelay");
    }

    function withdrawAfterSevenDays(uint256 miner, uint8 lost, uint8 extraTaken) external {
        vm.warp(block.timestamp + ESCAPE);
        _withdraw(bound(miner, 0, MINERS - 1), lost, extraTaken, "withdrawAfterSevenDays");
    }

    function postResult(uint256 marketIndex, uint256 seed) external {
        (bytes16 market, Markets.State state) = _market(marketIndex);
        if (state != Markets.State.Open) return;
        _keep(market, seed);
        vm.prank(settler);
        vault.postResult(market, posted[market], signed);
        done["postResult"]++;
    }

    function finish(uint256 marketIndex) external {
        (bytes16 market, Markets.State state) = _market(marketIndex);
        if (state != Markets.State.Posted) return;
        (, uint64 payableAt,) = vault.resultOf(market);
        if (block.timestamp < payableAt) vm.warp(payableAt);
        try vault.finish(market, posted[market]) {
            done["finish"]++;
        } catch (bytes memory reason) {
            require(bytes4(reason) == Results.LossesNotCollected.selector, "unexpected");
            vm.warp(payableAt + 30 days);
            vault.finish(market, posted[market]);
            done["finishScaled"]++;
        }
    }

    function flag(uint256 marketIndex) external {
        (bytes16 market, Markets.State state) = _market(marketIndex);
        (, uint64 payableAt, bool decided) = vault.resultOf(market);
        if (state != Markets.State.Posted || decided || block.timestamp >= payableAt) return;
        vm.prank(validatorWallet);
        vault.flag(market, VALIDATOR_UID, keccak256("computed"));
        done["flag"]++;
    }

    function confirm(uint256 marketIndex) external {
        (bytes16 market, Markets.State state) = _market(marketIndex);
        if (state != Markets.State.Flagged) return;
        vm.prank(owner);
        vault.confirm(market);
        done["confirm"]++;
    }

    function correct(uint256 marketIndex, uint256 seed) external {
        (bytes16 market, Markets.State state) = _market(marketIndex);
        if (state != Markets.State.Flagged) return;
        _keep(market, seed);
        vm.prank(owner);
        vault.correct(market, posted[market], signed);
        done["correct"]++;
    }

    function voidMarket(uint256 marketIndex) external {
        (bytes16 market, Markets.State state) = _market(marketIndex);
        if (state != Markets.State.Open && state != Markets.State.Posted && state != Markets.State.Flagged) return;
        vm.prank(owner);
        vault.void(market);
        done["voidMarket"]++;
    }

    function burn() external {
        if (vault.toBurn() == 0) return;
        vault.burn();
        done["burn"]++;
    }

    function marketsOpened() external view returns (uint256) {
        return markets.length;
    }

    function heldByTheVault() external view returns (uint256) {
        return _held(address(vault));
    }

    function _market(uint256 index) private view returns (bytes16 market, Markets.State state) {
        if (markets.length == 0) return (bytes16(0), Markets.State.None);
        market = markets[bound(index, 0, markets.length - 1)];
        state = vault.stateOf(market);
    }

    function _keep(bytes16 market, uint256 seed) private {
        delete posted[market];
        delete signed;
        uint256 payable_ = vault.poolOf(market);
        uint256 winner = seed % MINERS;
        for (uint256 index = 0; index < MINERS; index++) {
            uint256 loss =
                index == winner ? 0 : uint256(keccak256(abi.encode(seed, index))) % (_has(vault, hotkeys[index]) + 1);
            payable_ += loss;
            posted[market].push(Results.Payout(hotkeys[index], -int128(uint128(loss))));
            if (loss > 0) signed.push(_consent(vault, market, hotkeys[index], uint128(loss), uint64(seed)));
        }
        posted[market][winner].amount = int128(uint128(uint256(keccak256(abi.encode(seed, "gain"))) % (payable_ + 1)));
    }

    function _withdraw(uint256 miner, uint8 lost, uint8 extraTaken, string memory action) private {
        (uint128 pending,,) = vault.withdrawalOf(hotkeys[miner]);
        if (pending == 0) return;
        staking.loseOnEachTransfer(bound(lost, 0, 3));
        staking.takeExtraOnEachTransfer(bound(extraTaken, 0, 3));
        vm.prank(wallets[miner]);
        try vault.withdraw(hotkeys[miner]) {
            done[action]++;
        } catch (bytes memory reason) {
            bytes4 refusal = bytes4(reason);
            if (refusal == Accounts.WithdrawalNotReady.selector) {
                vm.prank(wallets[miner]);
                vault.cancelWithdrawal(hotkeys[miner]);
                done["withdrawalExpired"]++;
            } else {
                require(
                    refusal == Accounts.NothingFree.selector || refusal == Accounts.OwedAboveHeld.selector, "unexpected"
                );
                done["withdrawalRefused"]++;
            }
        }
        staking.loseOnEachTransfer(0);
        staking.takeExtraOnEachTransfer(0);
    }
}

contract SolvencyTest is ChainTest {
    Actions actions;
    Vault vault;

    function setUp() public {
        actions = new Actions();
        vault = actions.vault();
        targetContract(address(actions));
    }

    function _owedByEveryBalance() internal view returns (uint256 total) {
        for (uint256 miner = 0; miner < 4; miner++) {
            bytes32 hotkey = actions.hotkeys(miner);
            total += vault.free(hotkey) + vault.locked(hotkey);
        }
        for (uint256 market = 0; market < actions.marketsOpened(); market++) {
            total += vault.poolOf(actions.markets(market));
        }
        total += vault.toBurn();
    }

    function invariant_what_is_owed_is_the_sum_of_every_balance_and_never_above_what_is_held() public view {
        assertEq(vault.owed(), _owedByEveryBalance());
        assertLe(vault.owed(), actions.heldByTheVault());
    }

    function test_every_action_of_the_random_run_can_happen() public {
        actions.deposit(0, 100e9);
        actions.deposit(1, 100e9);
        actions.openMarket(50e9);
        actions.openMarket(50e9);
        actions.openMarket(50e9);
        actions.lock(0, 30e9);
        actions.lock(1, 30e9);
        actions.requestWithdrawal(0, 10e9);
        actions.withdrawAfterTheDelay(0, 0, 0);
        actions.requestWithdrawal(0, 10e9);
        actions.withdrawAfterSevenDays(0, 0, 0);
        actions.postResult(0, 7);
        actions.flag(0);
        actions.confirm(0);
        actions.finish(0);
        actions.exitAfterNinetyDays(1);
        actions.cancelExit(1);
        actions.burn();
        actions.postResult(1, 8);
        actions.flag(1);
        actions.correct(1, 9);
        actions.voidMarket(1);
        actions.voidMarket(2);

        string[14] memory names = [
            "deposit",
            "openMarket",
            "lock",
            "requestWithdrawal",
            "withdrawAfterTheDelay",
            "withdrawAfterSevenDays",
            "postResult",
            "finish",
            "flag",
            "confirm",
            "correct",
            "voidMarket",
            "exit",
            "burn"
        ];
        for (uint256 index = 0; index < names.length; index++) {
            assertGt(actions.done(names[index]), 0, names[index]);
        }
        assertEq(vault.owed(), _owedByEveryBalance());
    }
}
