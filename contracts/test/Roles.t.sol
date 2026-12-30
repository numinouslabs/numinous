// SPDX-License-Identifier: MIT
pragma solidity 0.8.24;

import {Markets} from "../src/Markets.sol";
import {Results} from "../src/Results.sol";
import {Roles} from "../src/Roles.sol";
import {ChainTest} from "./ChainTest.sol";
import {Vault} from "../src/Vault.sol";

contract RolesTest is ChainTest {
    bytes16 constant MARKET = bytes16(keccak256("market"));
    bytes16 constant OTHER_MARKET = bytes16(keccak256("other market"));
    bytes32 constant VALIDATOR = bytes32(uint256(3));
    uint16 constant VALIDATOR_UID = 38;
    uint128 constant SUBSIDY = 50e9;

    Vault vault;
    address validatorWallet = makeAddr("validator wallet");
    Results.Payout[] posted;
    Markets.Consent[] signed;

    function setUp() public {
        _startChain();
        vault = _newVault();
        staking.give(address(vault), vaultHotkey, 200e9);
        vm.startPrank(settler);
        vault.openMarket(MARKET, SUBSIDY);
        vault.openMarket(OTHER_MARKET, SUBSIDY);
        vm.stopPrank();
        _link(vault, HOTKEY, wallet);
        _deposit(vault, HOTKEY, wallet, DEPOSIT);
        _link(vault, VALIDATOR, validatorWallet);
        metagraph.register(VALIDATOR_UID, VALIDATOR, true);
        _lock(vault, HOTKEY, 30e9);
        posted.push(Results.Payout(HOTKEY, -20e9));
        signed.push(_consent(vault, MARKET, HOTKEY, 30e9, 1));
    }

    function _pause() internal {
        vm.prank(pauser);
        vault.pause();
    }

    function test_the_pause_key_and_the_owner_pause_and_only_the_owner_unpauses() public {
        vm.prank(settler);
        vm.expectRevert(Roles.NotThePauser.selector);
        vault.pause();
        _pause();
        vm.prank(pauser);
        vm.expectRevert(Roles.NotTheOwner.selector);
        vault.unpause();
        assertTrue(vault.paused());

        vm.startPrank(owner);
        vault.unpause();
        assertFalse(vault.paused());
        vault.pause();
        vm.stopPrank();

        assertTrue(vault.paused());
    }

    function test_a_pause_stops_deposits_markets_results_and_payouts() public {
        vm.prank(settler);
        vault.postResult(OTHER_MARKET, new Results.Payout[](0), new Markets.Consent[](0));
        vm.warp(block.timestamp + WAIT);
        staking.give(wallet, vaultHotkey, DEPOSIT);
        vm.prank(wallet);
        staking.approve(address(vault), NETUID, DEPOSIT);
        _pause();

        vm.prank(wallet);
        vm.expectRevert(Roles.IsPaused.selector);
        vault.deposit(HOTKEY, DEPOSIT);
        vm.startPrank(settler);
        vm.expectRevert(Roles.IsPaused.selector);
        vault.openMarket(bytes16(keccak256("new")), SUBSIDY);
        vm.expectRevert(Roles.IsPaused.selector);
        vault.postResult(MARKET, posted, signed);
        vm.stopPrank();
        vm.expectRevert(Roles.IsPaused.selector);
        vault.finish(OTHER_MARKET, new Results.Payout[](0));
    }

    function test_locks_are_posted_through_a_pause_so_a_withdrawal_keeps_its_delay() public {
        _pause();
        vm.prank(wallet);
        vault.requestWithdrawal(HOTKEY, 50e9);
        vm.warp(block.timestamp + DELAY);

        _lock(vault, HOTKEY, 40e9);
        vm.prank(wallet);
        vault.withdraw(HOTKEY);

        assertEq(vault.locked(HOTKEY), 40e9);
        assertEq(_held(wallet), 50e9);
    }

    function test_a_pause_never_holds_a_flag_the_owners_decisions_or_the_release_of_locks() public {
        vm.prank(settler);
        vault.postResult(MARKET, posted, signed);
        _pause();

        vm.prank(validatorWallet);
        vault.flag(MARKET, VALIDATOR_UID, keccak256("computed"));
        vm.prank(owner);
        vault.void(MARKET);
        _lock(vault, HOTKEY, 0);

        assertEq(vault.free(HOTKEY), DEPOSIT);
        assertTrue(vault.stateOf(MARKET) == Markets.State.Voided);
    }

    function test_a_paused_market_takes_no_result_while_locks_are_still_posted() public {
        vm.prank(pauser);
        vault.pauseMarket(MARKET);

        _lock(vault, HOTKEY, 40e9);
        vm.prank(settler);
        vm.expectRevert(Markets.MarketIsPaused.selector);
        vault.postResult(MARKET, posted, signed);

        assertEq(vault.locked(HOTKEY), 40e9);
    }

    function test_a_market_paused_after_its_result_is_not_paid_until_the_owner_unpauses_it() public {
        vm.prank(settler);
        vault.postResult(MARKET, posted, signed);
        vm.warp(block.timestamp + WAIT);
        vm.prank(pauser);
        vault.pauseMarket(MARKET);

        vm.expectRevert(Markets.MarketIsPaused.selector);
        vault.finish(MARKET, posted);
        vm.prank(pauser);
        vm.expectRevert(Roles.NotTheOwner.selector);
        vault.unpauseMarket(MARKET);
        vm.prank(owner);
        vault.unpauseMarket(MARKET);
        vault.finish(MARKET, posted);

        assertEq(_has(vault, HOTKEY), DEPOSIT - 20e9);
    }

    function test_the_owner_replaces_the_settler_and_the_old_key_stops_working() public {
        address next = makeAddr("next settler");
        vm.prank(settler);
        vm.expectRevert(Roles.NotTheOwner.selector);
        vault.setSettler(next);

        vm.prank(owner);
        vault.setSettler(next);

        vm.prank(settler);
        vm.expectRevert(Roles.NotTheSettler.selector);
        vault.postResult(MARKET, posted, signed);
        vm.prank(next);
        vault.postResult(MARKET, posted, signed);
        assertTrue(vault.stateOf(MARKET) == Markets.State.Posted);
    }

    function test_the_owner_replaces_the_pause_key() public {
        address next = makeAddr("next pauser");

        vm.prank(owner);
        vault.setPauser(next);

        vm.prank(pauser);
        vm.expectRevert(Roles.NotThePauser.selector);
        vault.pause();
        vm.prank(next);
        vault.pause();
        assertTrue(vault.paused());
    }

    function test_ownership_changes_only_when_the_offered_owner_accepts() public {
        address next = makeAddr("next owner");
        vm.prank(stranger);
        vm.expectRevert(Roles.NotTheOwner.selector);
        vault.offerOwnership(stranger);
        vm.prank(owner);
        vault.offerOwnership(next);
        vm.prank(stranger);
        vm.expectRevert(Roles.OwnershipNotOffered.selector);
        vault.acceptOwnership();
        assertEq(vault.owner(), owner);

        vm.prank(next);
        vault.acceptOwnership();

        assertEq(vault.owner(), next);
        vm.prank(owner);
        vm.expectRevert(Roles.NotTheOwner.selector);
        vault.setSettler(owner);
    }
}
