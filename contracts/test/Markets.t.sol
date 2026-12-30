// SPDX-License-Identifier: MIT
pragma solidity 0.8.24;

import {Accounts} from "../src/Accounts.sol";
import {Markets} from "../src/Markets.sol";
import {ChainTest} from "./ChainTest.sol";
import {Roles} from "../src/Roles.sol";
import {Vault} from "../src/Vault.sol";

contract MarketsTest is ChainTest {
    bytes16 constant MARKET = bytes16(keccak256("market"));
    bytes16 constant OTHER_MARKET = bytes16(keccak256("other market"));
    bytes32 constant OTHER_HOTKEY = keccak256("other miner hotkey");
    bytes32 constant TRADES_HASH = keccak256("trades");
    uint128 constant SUBSIDY = 50e9;
    uint256 constant HOUSE = 200e9;
    uint256 constant RESERVE = 1e9;

    Vault vault;
    address otherWallet = makeAddr("other wallet");

    function setUp() public {
        _startChain();
        vault = _newVault();
        staking.give(address(vault), vaultHotkey, HOUSE);
        _link(vault, HOTKEY, wallet);
        _deposit(vault, HOTKEY, wallet, DEPOSIT);
        vm.prank(settler);
        vault.openMarket(MARKET, SUBSIDY);
    }

    function test_a_market_opens_with_its_subsidy_taken_from_the_house() public view {
        assertTrue(vault.stateOf(MARKET) == Markets.State.Open);
        assertEq(vault.poolOf(MARKET), SUBSIDY);
        assertEq(vault.house(), HOUSE - SUBSIDY);
        assertEq(vault.owed(), DEPOSIT + SUBSIDY);
    }

    function test_a_market_does_not_open_twice_or_above_what_the_house_holds() public {
        vm.startPrank(settler);
        vm.expectRevert(Markets.MarketExists.selector);
        vault.openMarket(MARKET, SUBSIDY);
        vm.expectRevert(Markets.HouseShort.selector);
        vault.openMarket(OTHER_MARKET, uint128(HOUSE - SUBSIDY - RESERVE + 1));
        vm.stopPrank();

        assertEq(vault.house(), HOUSE - SUBSIDY);
    }

    function test_a_subsidy_is_never_taken_from_what_miners_deposited() public {
        vm.prank(settler);
        vault.openMarket(OTHER_MARKET, uint128(HOUSE - SUBSIDY - RESERVE));

        assertEq(vault.house(), RESERVE);
        assertEq(vault.free(HOTKEY), DEPOSIT);
        assertEq(_held(address(vault)), vault.owed() + RESERVE);
    }

    function test_only_the_settler_opens_markets_and_posts_locks() public {
        Markets.Lock[] memory locks = new Markets.Lock[](1);
        locks[0] = Markets.Lock(HOTKEY, 10e9);

        vm.startPrank(stranger);
        vm.expectRevert(Roles.NotTheSettler.selector);
        vault.openMarket(OTHER_MARKET, SUBSIDY);
        vm.expectRevert(Roles.NotTheSettler.selector);
        vault.postLocks(uint64(block.timestamp), 1, TRADES_HASH, locks);
        vm.stopPrank();

        assertEq(vault.locked(HOTKEY), 0);
    }

    function test_a_lock_moves_free_balance_into_the_locked_total_of_its_miner() public {
        _lock(vault, HOTKEY, 30e9);

        assertEq(vault.locked(HOTKEY), 30e9);
        assertEq(vault.free(HOTKEY), DEPOSIT - 30e9);
        assertEq(vault.owed(), DEPOSIT + SUBSIDY);
    }

    function test_a_lower_lock_gives_the_difference_back() public {
        _lock(vault, HOTKEY, 30e9);

        _lock(vault, HOTKEY, 12e9);

        assertEq(vault.locked(HOTKEY), 12e9);
        assertEq(vault.free(HOTKEY), DEPOSIT - 12e9);
    }

    function test_the_same_lock_posted_twice_changes_nothing() public {
        _lock(vault, HOTKEY, 30e9);

        _lock(vault, HOTKEY, 30e9);

        assertEq(vault.locked(HOTKEY), 30e9);
        assertEq(vault.free(HOTKEY), DEPOSIT - 30e9);
    }

    function test_a_lock_is_the_total_of_a_miner_not_an_addition() public {
        _lock(vault, HOTKEY, 30e9);
        _lock(vault, HOTKEY, 45e9);

        assertEq(vault.locked(HOTKEY), 45e9);
        assertEq(_has(vault, HOTKEY), DEPOSIT);
    }

    function test_a_deposit_made_after_a_lock_is_free() public {
        _lock(vault, HOTKEY, 30e9);

        _deposit(vault, HOTKEY, wallet, 7e9);

        assertEq(vault.locked(HOTKEY), 30e9);
        assertEq(vault.free(HOTKEY), DEPOSIT - 30e9 + 7e9);
    }

    function test_a_miner_short_of_balance_is_locked_for_what_it_has_and_the_rest_of_the_batch_stands() public {
        _link(vault, OTHER_HOTKEY, otherWallet);
        _deposit(vault, OTHER_HOTKEY, otherWallet, DEPOSIT);
        Markets.Lock[] memory locks = new Markets.Lock[](2);
        locks[0] = Markets.Lock(HOTKEY, uint128(DEPOSIT + 5e9));
        locks[1] = Markets.Lock(OTHER_HOTKEY, 20e9);

        vm.expectEmit();
        emit Markets.LockShort(HOTKEY, 5e9);
        vm.prank(settler);
        vault.postLocks(uint64(block.timestamp), 1, TRADES_HASH, locks);

        assertEq(vault.locked(HOTKEY), DEPOSIT);
        assertEq(vault.free(HOTKEY), 0);
        assertEq(vault.locked(OTHER_HOTKEY), 20e9);
    }

    function test_a_short_lock_is_completed_after_a_later_deposit() public {
        _lock(vault, HOTKEY, uint128(DEPOSIT + 5e9));
        vm.warp(block.timestamp + 10 days);
        _deposit(vault, HOTKEY, wallet, 5e9);

        _lock(vault, HOTKEY, uint128(DEPOSIT + 5e9));

        assertEq(vault.locked(HOTKEY), DEPOSIT + 5e9);
        assertEq(vault.free(HOTKEY), 0);
    }

    function test_a_lock_on_a_hotkey_with_nothing_locks_nothing() public {
        _lock(vault, OTHER_HOTKEY, 20e9);

        assertEq(_has(vault, OTHER_HOTKEY), 0);
        assertEq(vault.owed(), DEPOSIT + SUBSIDY);
    }

    function test_the_owner_resets_the_count_of_trades_a_settler_left() public {
        vm.prank(settler);
        vault.postLocks(uint64(block.timestamp), type(uint64).max, TRADES_HASH, new Markets.Lock[](0));

        vm.prank(stranger);
        vm.expectRevert(Roles.NotTheOwner.selector);
        vault.setTradesPosted(41, TRADES_HASH);
        vm.prank(owner);
        vault.setTradesPosted(41, TRADES_HASH);
        vm.prank(settler);
        vault.postLocks(uint64(block.timestamp), 42, TRADES_HASH, new Markets.Lock[](0));

        assertEq(vault.tradesPosted(), 42);
    }

    function test_a_trade_is_signed_over_this_vault_this_chain_the_market_and_its_limit() public view {
        Markets.Consent memory consent = Markets.Consent(30e9, 4, 1_800_000_060, keccak256("shares"), R, S);

        bytes32 expected = sha256(
            bytes.concat(
                "numinous vault trade",
                bytes32(block.chainid),
                bytes20(address(vault)),
                MARKET,
                bytes8(uint64(4)),
                bytes8(uint64(1_800_000_060)),
                keccak256("shares"),
                bytes16(uint128(30e9))
            )
        );

        assertEq(vault.tradeMessage(MARKET, consent), expected);
    }

    function test_a_post_stamps_the_locks_and_keeps_the_hash_of_the_trades() public {
        vm.warp(block.timestamp + 30 minutes);
        uint64 until = uint64(block.timestamp - 1 minutes);

        vm.startPrank(settler);
        vault.postLocks(until, 41, TRADES_HASH, new Markets.Lock[](0));
        vm.expectRevert(Markets.TradesOutOfOrder.selector);
        vault.postLocks(until, 40, TRADES_HASH, new Markets.Lock[](0));
        vm.expectRevert(Accounts.StampOutOfOrder.selector);
        vault.postLocks(until - 1, 41, TRADES_HASH, new Markets.Lock[](0));
        vm.stopPrank();

        assertEq(vault.locksPostedUntil(), until);
        assertEq(vault.tradesPosted(), 41);
        assertEq(vault.tradesHash(), TRADES_HASH);
    }

    function test_a_lock_posted_after_a_withdrawal_request_goes_first() public {
        vm.prank(wallet);
        vault.requestWithdrawal(HOTKEY, uint128(DEPOSIT));
        vm.warp(block.timestamp + DELAY);

        _lock(vault, HOTKEY, 70e9);
        vm.prank(wallet);
        vault.withdraw(HOTKEY);

        assertEq(_held(wallet), DEPOSIT - 70e9);
        assertEq(vault.locked(HOTKEY), 70e9);
        assertEq(vault.free(HOTKEY), 0);
        assertEq(vault.owed(), 70e9 + SUBSIDY);
    }

    function test_locked_money_does_not_leave_even_through_the_seven_day_escape() public {
        _lock(vault, HOTKEY, 70e9);
        vm.prank(wallet);
        vault.requestWithdrawal(HOTKEY, uint128(DEPOSIT - 70e9));
        vm.warp(block.timestamp + ESCAPE);

        vm.startPrank(wallet);
        vault.withdraw(HOTKEY);
        vm.expectRevert(Accounts.AboveTheFreeBalance.selector);
        vault.requestWithdrawal(HOTKEY, 1e9);
        vm.stopPrank();

        assertEq(_held(wallet), DEPOSIT - 70e9);
        assertEq(vault.locked(HOTKEY), 70e9);
    }

    function test_a_withdrawal_left_with_nothing_by_a_lock_is_refused_and_can_be_cancelled() public {
        vm.prank(wallet);
        vault.requestWithdrawal(HOTKEY, uint128(DEPOSIT));
        vm.warp(block.timestamp + DELAY);
        _lock(vault, HOTKEY, uint128(DEPOSIT));

        vm.startPrank(wallet);
        vm.expectRevert(Accounts.NothingFree.selector);
        vault.withdraw(HOTKEY);
        vault.cancelWithdrawal(HOTKEY);
        vm.stopPrank();

        (uint128 amount,,) = vault.withdrawalOf(HOTKEY);
        assertEq(amount, 0);
    }

    function test_a_withdrawal_the_chain_refuses_as_too_small_stays_requested() public {
        staking.refuseTransfersBelow(MINIMUM);
        vm.prank(wallet);
        vault.requestWithdrawal(HOTKEY, uint128(DEPOSIT));
        vm.warp(block.timestamp + DELAY);
        _lock(vault, HOTKEY, uint128(DEPOSIT - MINIMUM + 1));

        vm.prank(wallet);
        vm.expectRevert();
        vault.withdraw(HOTKEY);

        (uint128 amount,,) = vault.withdrawalOf(HOTKEY);
        assertEq(amount, DEPOSIT);
        assertEq(vault.free(HOTKEY), MINIMUM - 1);
    }

    function test_only_its_wallet_asks_for_a_miners_exit_and_only_once() public {
        vm.prank(stranger);
        vm.expectRevert(Accounts.NotTheWallet.selector);
        vault.requestExit(HOTKEY);
        vm.prank(settler);
        vm.expectRevert(Accounts.NotTheWallet.selector);
        vault.requestExit(HOTKEY);

        vm.startPrank(wallet);
        vault.requestExit(HOTKEY);
        vm.expectRevert(Accounts.ExitAlreadyRequested.selector);
        vault.requestExit(HOTKEY);
        vm.stopPrank();

        assertEq(vault.exitAt(HOTKEY), block.timestamp + 90 days);
    }

    function test_locks_keep_applying_to_a_miner_until_its_exit_is_ninety_days_old() public {
        vm.prank(wallet);
        vault.requestExit(HOTKEY);
        vm.warp(block.timestamp + 90 days - 1);

        _lock(vault, HOTKEY, 70e9);
        vm.expectRevert(Accounts.ExitNotReady.selector);
        vault.exit(HOTKEY);

        assertEq(vault.locked(HOTKEY), 70e9);
    }

    function test_ninety_days_after_asking_a_miner_is_unlocked_and_no_lock_applies_to_it_again() public {
        _lock(vault, HOTKEY, 70e9);
        vm.prank(wallet);
        vault.requestExit(HOTKEY);
        vm.warp(block.timestamp + 90 days);

        vm.prank(stranger);
        vault.exit(HOTKEY);
        vm.expectEmit();
        emit Markets.LockIgnored(HOTKEY, type(uint128).max);
        _lock(vault, HOTKEY, type(uint128).max);
        _deposit(vault, HOTKEY, wallet, 5e9);
        _lock(vault, HOTKEY, type(uint128).max);

        assertEq(vault.locked(HOTKEY), 0);
        assertEq(vault.free(HOTKEY), DEPOSIT + 5e9);
        assertEq(vault.owed(), DEPOSIT + 5e9 + SUBSIDY);
    }

    function test_a_settler_that_locks_everything_and_never_stops_posting_cannot_hold_a_miner_past_its_exit() public {
        _lock(vault, HOTKEY, type(uint128).max);
        vm.prank(wallet);
        vault.requestExit(HOTKEY);
        for (uint256 round = 0; round < 12; round++) {
            vm.warp(block.timestamp + 10 days);
            _lock(vault, HOTKEY, type(uint128).max);
        }

        vault.exit(HOTKEY);
        vm.startPrank(wallet);
        vault.requestWithdrawal(HOTKEY, uint128(DEPOSIT));
        vm.warp(block.timestamp + ESCAPE);
        vault.withdraw(HOTKEY);
        vm.stopPrank();

        assertEq(_held(wallet), DEPOSIT);
        assertEq(_has(vault, HOTKEY), 0);
    }

    function test_a_cancelled_exit_puts_the_miner_back_under_locks() public {
        vm.startPrank(wallet);
        vault.requestExit(HOTKEY);
        vm.warp(block.timestamp + 90 days);
        vault.cancelExit(HOTKEY);
        vm.stopPrank();

        _lock(vault, HOTKEY, 70e9);
        vm.expectRevert(Accounts.ExitNotReady.selector);
        vault.exit(HOTKEY);

        assertEq(vault.locked(HOTKEY), 70e9);
        assertEq(vault.exitAt(HOTKEY), 0);
    }

    function test_one_miner_past_its_exit_does_not_break_the_locks_of_the_others() public {
        _link(vault, OTHER_HOTKEY, otherWallet);
        _deposit(vault, OTHER_HOTKEY, otherWallet, DEPOSIT);
        vm.prank(wallet);
        vault.requestExit(HOTKEY);
        vm.warp(block.timestamp + 90 days);
        Markets.Lock[] memory locks = new Markets.Lock[](2);
        locks[0] = Markets.Lock(HOTKEY, 30e9);
        locks[1] = Markets.Lock(OTHER_HOTKEY, 20e9);

        vm.prank(settler);
        vault.postLocks(uint64(block.timestamp), 1, TRADES_HASH, locks);

        assertEq(vault.locked(HOTKEY), 0);
        assertEq(vault.locked(OTHER_HOTKEY), 20e9);
    }

    function test_the_house_keeps_a_reserve_that_covers_a_transfer_costing_more_than_asked() public {
        vm.prank(settler);
        vault.openMarket(OTHER_MARKET, uint128(HOUSE - SUBSIDY - RESERVE));
        staking.takeExtraOnEachTransfer(1);
        vm.prank(wallet);
        vault.requestWithdrawal(HOTKEY, 40e9);
        vm.warp(block.timestamp + ESCAPE);

        vm.prank(wallet);
        vault.withdraw(HOTKEY);

        assertEq(vault.house(), RESERVE - 1);
        assertEq(_held(wallet), 40e9);
    }

    function test_a_transfer_that_would_leave_less_than_is_owed_is_refused() public {
        vm.prank(settler);
        vault.openMarket(OTHER_MARKET, uint128(HOUSE - SUBSIDY - RESERVE));
        staking.takeExtraOnEachTransfer(RESERVE + 1);
        vm.prank(wallet);
        vault.requestWithdrawal(HOTKEY, 40e9);
        vm.warp(block.timestamp + ESCAPE);

        vm.prank(wallet);
        vm.expectRevert(Accounts.OwedAboveHeld.selector);
        vault.withdraw(HOTKEY);
    }
}
