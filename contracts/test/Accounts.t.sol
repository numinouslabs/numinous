// SPDX-License-Identifier: MIT
pragma solidity 0.8.24;

import {Accounts} from "../src/Accounts.sol";
import {Vault} from "../src/Vault.sol";
import {ChainTest} from "./ChainTest.sol";

contract AccountsTest is ChainTest {
    Vault vault;

    function setUp() public {
        _startChain();
        vault = _newVault();
    }

    function _link(bytes32 hotkey, address as_) internal {
        _link(vault, hotkey, as_);
    }

    function _deposit(uint256 amount) internal {
        _deposit(vault, HOTKEY, wallet, amount);
    }

    function _linkedWithDeposit() internal {
        _link(HOTKEY, wallet);
        _deposit(DEPOSIT);
    }

    function _request(uint128 amount) internal {
        vm.prank(wallet);
        vault.requestWithdrawal(HOTKEY, amount);
    }

    function test_a_wallet_is_linked_to_the_hotkey_that_signed_for_it() public {
        _link(HOTKEY, wallet);

        assertEq(vault.walletOf(HOTKEY), wallet);
    }

    function test_a_signature_for_one_wallet_does_not_link_another() public {
        sr25519.sign(vault.linkMessage(HOTKEY, wallet), HOTKEY, R, S);

        vm.prank(stranger);
        vm.expectRevert(Accounts.NotSignedByTheHotkey.selector);
        vault.link(HOTKEY, R, S);
    }

    function test_a_link_is_signed_for_one_vault_on_one_chain() public {
        bytes32 here = vault.linkMessage(HOTKEY, wallet);
        Vault other = new Vault(Vault.Keys(owner, settler, pauser), NETUID, _settings());
        vm.chainId(945);

        assertNotEq(vault.linkMessage(HOTKEY, wallet), here);
        vm.chainId(31337);
        assertNotEq(other.linkMessage(HOTKEY, wallet), here);
    }

    function test_the_hotkey_cannot_link_a_second_wallet() public {
        _link(HOTKEY, wallet);
        sr25519.sign(vault.linkMessage(HOTKEY, stranger), HOTKEY, R, S);

        vm.prank(stranger);
        vm.expectRevert(Accounts.AlreadyLinked.selector);
        vault.link(HOTKEY, R, S);
    }

    function test_only_the_wallet_hands_the_account_over_and_the_new_wallet_accepts() public {
        _linkedWithDeposit();
        address next = makeAddr("next");

        vm.prank(stranger);
        vm.expectRevert(Accounts.NotTheWallet.selector);
        vault.offerAccount(HOTKEY, stranger);
        vm.prank(wallet);
        vault.offerAccount(HOTKEY, next);
        vm.prank(stranger);
        vm.expectRevert(Accounts.NotOffered.selector);
        vault.acceptAccount(HOTKEY);
        vm.prank(next);
        vault.acceptAccount(HOTKEY);

        assertEq(vault.walletOf(HOTKEY), next);
        vm.prank(wallet);
        vm.expectRevert(Accounts.NotTheWallet.selector);
        vault.requestWithdrawal(HOTKEY, MINIMUM);
    }

    function test_a_deposit_credits_what_arrived() public {
        _link(HOTKEY, wallet);
        staking.loseOnEachTransfer(1);

        _deposit(DEPOSIT);

        assertEq(vault.free(HOTKEY), DEPOSIT - 1);
        assertEq(_held(address(vault)), DEPOSIT - 1);
        assertEq(_held(wallet), 0);
    }

    function test_a_deposit_comes_only_from_the_wallet_and_only_from_what_it_approved() public {
        _link(HOTKEY, wallet);
        staking.give(wallet, vaultHotkey, DEPOSIT);
        staking.give(stranger, vaultHotkey, DEPOSIT);

        vm.prank(stranger);
        vm.expectRevert(Accounts.NotTheWallet.selector);
        vault.deposit(HOTKEY, DEPOSIT);
        vm.prank(wallet);
        vm.expectRevert();
        vault.deposit(HOTKEY, DEPOSIT);

        assertEq(vault.free(HOTKEY), 0);
    }

    function test_a_deposit_of_nothing_is_refused() public {
        _link(HOTKEY, wallet);

        vm.prank(wallet);
        vm.expectRevert(Accounts.NothingArrived.selector);
        vault.deposit(HOTKEY, 0);
    }

    function test_a_withdrawal_is_requested_within_the_free_balance_and_above_the_minimum() public {
        _linkedWithDeposit();

        vm.startPrank(wallet);
        vm.expectRevert(Accounts.BelowTheMinimum.selector);
        vault.requestWithdrawal(HOTKEY, MINIMUM - 1);
        vm.expectRevert(Accounts.AboveTheFreeBalance.selector);
        vault.requestWithdrawal(HOTKEY, uint128(DEPOSIT + 1));
        vault.requestWithdrawal(HOTKEY, uint128(DEPOSIT));
        vm.expectRevert(Accounts.WithdrawalPending.selector);
        vault.requestWithdrawal(HOTKEY, MINIMUM);
        vm.stopPrank();

        (uint128 amount, uint64 requestedAt, uint64 readyAt) = vault.withdrawalOf(HOTKEY);
        assertEq(amount, DEPOSIT);
        assertEq(requestedAt, block.timestamp);
        assertEq(readyAt, block.timestamp + DELAY);
    }

    function test_a_cancelled_withdrawal_can_be_requested_again() public {
        _linkedWithDeposit();
        _request(MINIMUM);

        vm.startPrank(wallet);
        vault.cancelWithdrawal(HOTKEY);
        vm.expectRevert(Accounts.NoWithdrawal.selector);
        vault.withdraw(HOTKEY);
        vault.requestWithdrawal(HOTKEY, 2 * MINIMUM);
        vm.stopPrank();

        (uint128 amount,,) = vault.withdrawalOf(HOTKEY);
        assertEq(amount, 2 * MINIMUM);
    }

    function test_a_withdrawal_waits_for_the_delay_and_for_locks_posted_past_its_request() public {
        _linkedWithDeposit();
        _request(40e9);
        uint64 requestedAt = uint64(block.timestamp);

        vm.warp(requestedAt + DELAY - 1);
        _stamp(vault, requestedAt + 1);
        vm.prank(wallet);
        vm.expectRevert(Accounts.WithdrawalNotReady.selector);
        vault.withdraw(HOTKEY);
        vm.warp(requestedAt + DELAY);
        vm.prank(wallet);
        vault.withdraw(HOTKEY);

        assertEq(vault.free(HOTKEY), 60e9);
        assertEq(_held(wallet), 40e9);
        assertEq(_held(address(vault)), 60e9);
        (uint128 amount,,) = vault.withdrawalOf(HOTKEY);
        assertEq(amount, 0);
    }

    function test_a_withdrawal_does_not_pass_locks_not_posted_past_its_request() public {
        _linkedWithDeposit();
        vm.warp(block.timestamp + 1 hours);
        _stamp(vault, uint64(block.timestamp));
        _request(40e9);

        vm.warp(block.timestamp + 6 days);
        vm.prank(wallet);
        vm.expectRevert(Accounts.WithdrawalNotReady.selector);
        vault.withdraw(HOTKEY);
    }

    function test_after_seven_days_a_withdrawal_completes_whatever_was_posted() public {
        _linkedWithDeposit();
        _request(40e9);

        vm.warp(block.timestamp + 7 days);
        vm.prank(wallet);
        vault.withdraw(HOTKEY);

        assertEq(_held(wallet), 40e9);
    }

    function test_a_request_stops_being_ready_fourteen_days_after_it_was_made() public {
        _linkedWithDeposit();
        _request(40e9);
        _stamp(vault, uint64(block.timestamp));
        vm.warp(block.timestamp + 14 days + 1);

        vm.startPrank(wallet);
        vm.expectRevert(Accounts.WithdrawalNotReady.selector);
        vault.withdraw(HOTKEY);
        vm.warp(block.timestamp + 365 days);
        vm.expectRevert(Accounts.WithdrawalNotReady.selector);
        vault.withdraw(HOTKEY);
        vm.stopPrank();

        assertEq(_held(wallet), 0);
    }

    function test_a_request_that_stopped_being_ready_is_cancelled_and_made_again() public {
        _linkedWithDeposit();
        _request(40e9);
        vm.warp(block.timestamp + 30 days);

        vm.startPrank(wallet);
        vault.cancelWithdrawal(HOTKEY);
        vault.requestWithdrawal(HOTKEY, 40e9);
        vm.warp(block.timestamp + 14 days);
        vault.withdraw(HOTKEY);
        vm.stopPrank();

        assertEq(_held(wallet), 40e9);
    }

    function test_no_wallet_is_linked_to_the_all_zero_hotkey() public {
        sr25519.sign(vault.linkMessage(bytes32(0), stranger), bytes32(0), R, S);

        vm.prank(stranger);
        vm.expectRevert(Accounts.NotSignedByTheHotkey.selector);
        vault.link(bytes32(0), R, S);
    }

    function test_only_the_wallet_withdraws_and_it_is_paid_to_the_wallet() public {
        _linkedWithDeposit();
        _request(40e9);
        vm.warp(block.timestamp + 7 days);

        vm.prank(stranger);
        vm.expectRevert(Accounts.NotTheWallet.selector);
        vault.withdraw(HOTKEY);

        assertEq(_held(stranger), 0);
        assertEq(vault.free(HOTKEY), DEPOSIT);
    }

    function test_locks_are_stamped_forward_and_never_ahead_of_the_clock() public {
        uint64 nowAt = uint64(block.timestamp);
        _stamp(vault, nowAt - 10);

        vm.expectRevert(Accounts.StampOutOfOrder.selector);
        _stamp(vault, nowAt - 11);
        vm.expectRevert(Accounts.StampOutOfOrder.selector);
        _stamp(vault, nowAt + 1);
        _stamp(vault, nowAt);

        assertEq(vault.locksPostedUntil(), nowAt);
    }

    function testFuzz_what_is_owed_never_exceeds_what_is_held(uint64 deposited, uint64 withdrawn, uint8 lost) public {
        deposited = uint64(bound(deposited, MINIMUM + 255, HOLDING_LIMIT));
        _link(HOTKEY, wallet);
        staking.loseOnEachTransfer(lost);
        _deposit(deposited);
        withdrawn = uint64(bound(withdrawn, MINIMUM, vault.free(HOTKEY)));
        _request(withdrawn);
        vm.warp(block.timestamp + 7 days);

        vm.prank(wallet);
        vault.withdraw(HOTKEY);

        assertEq(vault.free(HOTKEY), _held(address(vault)));
        assertEq(_held(wallet), withdrawn - lost);
    }
}
