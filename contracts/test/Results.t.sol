// SPDX-License-Identifier: MIT
pragma solidity 0.8.24;

import {Accounts} from "../src/Accounts.sol";
import {Markets} from "../src/Markets.sol";
import {Results} from "../src/Results.sol";
import {ChainTest} from "./ChainTest.sol";
import {Roles} from "../src/Roles.sol";
import {Vault} from "../src/Vault.sol";

contract ResultsTest is ChainTest {
    bytes16 constant MARKET = bytes16(keccak256("market"));
    bytes16 constant OTHER_MARKET = bytes16(keccak256("other market"));
    bytes32 constant WINNER = bytes32(uint256(1));
    bytes32 constant LOSER = bytes32(uint256(2));
    bytes32 constant FLAT = bytes32(uint256(3));
    uint128 constant SUBSIDY = 50e9;
    uint128 constant LIMIT = 30e9;
    uint256 constant HOUSE = 200e9;

    Vault vault;
    address loserWallet = makeAddr("loser");

    function setUp() public {
        _startChain();
        vault = _newVault();
        staking.give(address(vault), vaultHotkey, HOUSE);
        vm.prank(settler);
        vault.openMarket(MARKET, SUBSIDY);
        _join(WINNER, makeAddr("winner"), 10e9);
        _join(LOSER, loserWallet, LIMIT);
        _join(FLAT, makeAddr("flat"), 20e9);
    }

    function _join(bytes32 hotkey, address from, uint128 locked) internal {
        _link(vault, hotkey, from);
        _deposit(vault, hotkey, from, DEPOSIT);
        _lock(vault, hotkey, locked);
    }

    function _result(int128 winner, int128 loser) internal pure returns (Results.Payout[] memory payouts) {
        payouts = new Results.Payout[](2);
        payouts[0] = Results.Payout(WINNER, winner);
        payouts[1] = Results.Payout(LOSER, loser);
    }

    function _signed(bytes16 market, bytes32 hotkey, uint128 limit)
        internal
        returns (Markets.Consent[] memory consents)
    {
        consents = new Markets.Consent[](1);
        consents[0] = _consent(vault, market, hotkey, limit, 1);
    }

    function _posted(int128 winner, int128 loser) internal returns (Results.Payout[] memory payouts) {
        payouts = _result(winner, loser);
        Markets.Consent[] memory consents = _signed(MARKET, LOSER, LIMIT);
        vm.prank(settler);
        vault.postResult(MARKET, payouts, consents);
    }

    function _refused(Results.Payout[] memory payouts, Markets.Consent[] memory consents, bytes4 reason) internal {
        vm.prank(settler);
        vm.expectRevert(reason);
        vault.postResult(MARKET, payouts, consents);
    }

    function test_a_posted_result_pays_nothing() public {
        _posted(40e9, -25e9);

        assertTrue(vault.stateOf(MARKET) == Markets.State.Posted);
        assertEq(vault.free(WINNER), DEPOSIT - 10e9);
        assertEq(vault.locked(LOSER), LIMIT);
        assertEq(_has(vault, LOSER), DEPOSIT);
    }

    function test_only_the_settler_posts_a_result_and_only_once() public {
        Results.Payout[] memory payouts = _result(40e9, -25e9);
        Markets.Consent[] memory consents = _signed(MARKET, LOSER, LIMIT);

        vm.prank(stranger);
        vm.expectRevert(Roles.NotTheSettler.selector);
        vault.postResult(MARKET, payouts, consents);
        vm.startPrank(settler);
        vault.postResult(MARKET, payouts, consents);
        vm.expectRevert(Markets.MarketNotOpen.selector);
        vault.postResult(MARKET, payouts, consents);
        vm.stopPrank();
    }

    function test_a_result_taking_more_than_the_limit_the_miner_signed_is_refused() public {
        _refused(_result(40e9, -int128(LIMIT) - 1), _signed(MARKET, LOSER, LIMIT), Results.AboveTheSignedLimit.selector);
    }

    function test_a_result_takes_nothing_from_a_miner_who_signed_nothing() public {
        Markets.Consent[] memory unsigned = new Markets.Consent[](1);
        unsigned[0] = Markets.Consent(LIMIT, 1, uint64(block.timestamp), keccak256("shares"), R, S);

        _refused(_result(40e9, -25e9), unsigned, Accounts.NotSignedByTheHotkey.selector);
        _refused(_result(40e9, -25e9), new Markets.Consent[](0), Results.LossNotSigned.selector);
        _refused(_result(40e9, -1), new Markets.Consent[](0), Results.LossNotSigned.selector);
    }

    function test_a_signature_raised_after_signing_takes_nothing() public {
        Markets.Consent[] memory consents = _signed(MARKET, LOSER, 10e9);
        consents[0].limit = LIMIT;

        _refused(_result(40e9, -25e9), consents, Accounts.NotSignedByTheHotkey.selector);
    }

    function test_a_signature_for_one_market_takes_nothing_in_another() public {
        vm.prank(settler);
        vault.openMarket(OTHER_MARKET, SUBSIDY);

        _refused(_result(40e9, -25e9), _signed(OTHER_MARKET, LOSER, LIMIT), Accounts.NotSignedByTheHotkey.selector);
    }

    function test_a_signature_of_one_miner_takes_nothing_from_another() public {
        _refused(_result(40e9, -25e9), _signed(MARKET, FLAT, LIMIT), Accounts.NotSignedByTheHotkey.selector);
    }

    function test_a_result_carries_one_signature_for_each_loss_and_no_other() public {
        Markets.Consent[] memory two = new Markets.Consent[](2);
        two[0] = _consent(vault, MARKET, LOSER, LIMIT, 1);
        two[1] = _consent(vault, MARKET, WINNER, LIMIT, 1);

        _refused(_result(40e9, -25e9), two, Results.LossNotSigned.selector);
        _refused(_result(40e9, 0), two, Results.LossNotSigned.selector);
    }

    function test_a_result_with_only_gains_needs_no_signature() public {
        vm.prank(settler);
        vault.postResult(MARKET, _result(40e9, 5e9), new Markets.Consent[](0));

        assertTrue(vault.stateOf(MARKET) == Markets.State.Posted);
    }

    function test_a_result_paying_more_than_the_pool_and_the_losses_is_refused() public {
        _refused(
            _result(int128(SUBSIDY) + 25e9 + 1, -25e9), _signed(MARKET, LOSER, LIMIT), Results.GainsAbovePool.selector
        );
    }

    function test_a_result_naming_a_miner_twice_is_refused() public {
        Results.Payout[] memory payouts = new Results.Payout[](2);
        payouts[0] = Results.Payout(LOSER, -10e9);
        payouts[1] = Results.Payout(LOSER, -10e9);
        Markets.Consent[] memory consents = new Markets.Consent[](2);
        consents[0] = _consent(vault, MARKET, LOSER, LIMIT, 1);
        consents[1] = consents[0];

        _refused(payouts, consents, Results.PayoutsOutOfOrder.selector);
    }

    function test_a_result_is_not_finished_before_its_wait_or_with_other_payouts() public {
        Results.Payout[] memory payouts = _posted(40e9, -25e9);

        vm.warp(block.timestamp + WAIT - 1);
        vm.expectRevert(Results.WaitNotOver.selector);
        vault.finish(MARKET, payouts);
        vm.warp(block.timestamp + 1);
        vm.expectRevert(Results.NotThePostedResult.selector);
        vault.finish(MARKET, _result(41e9, -25e9));

        assertEq(vault.free(WINNER), DEPOSIT - 10e9);
    }

    function test_anyone_finishes_a_result_after_its_wait_and_the_rest_of_the_pool_is_set_to_burn() public {
        Results.Payout[] memory payouts = _posted(40e9, -25e9);
        vm.warp(block.timestamp + WAIT);
        uint256 owed = vault.owed();

        vm.prank(stranger);
        vault.finish(MARKET, payouts);

        assertTrue(vault.stateOf(MARKET) == Markets.State.Final);
        assertEq(_has(vault, WINNER), DEPOSIT + 40e9);
        assertEq(_has(vault, LOSER), DEPOSIT - 25e9);
        assertEq(vault.poolOf(MARKET), 0);
        assertEq(vault.toBurn(), SUBSIDY + 25e9 - 40e9);
        assertEq(vault.owed(), owed);
        vm.expectRevert(Results.NotPosted.selector);
        vault.finish(MARKET, payouts);
    }

    function test_a_loss_is_taken_from_what_is_locked_and_a_gain_is_free_at_once() public {
        Results.Payout[] memory payouts = _posted(40e9, -25e9);
        vm.warp(block.timestamp + WAIT);

        vault.finish(MARKET, payouts);

        assertEq(vault.locked(LOSER), LIMIT - 25e9);
        assertEq(vault.free(LOSER), DEPOSIT - LIMIT);
        assertEq(vault.locked(WINNER), 10e9);
        assertEq(vault.free(WINNER), DEPOSIT - 10e9 + 40e9);
    }

    function test_a_loss_above_what_is_locked_takes_the_rest_from_the_free_balance() public {
        Results.Payout[] memory payouts = _posted(40e9, -25e9);
        _lock(vault, LOSER, 10e9);
        vm.warp(block.timestamp + WAIT);

        vault.finish(MARKET, payouts);

        assertEq(vault.locked(LOSER), 0);
        assertEq(vault.free(LOSER), DEPOSIT - 25e9);
    }

    function _loserLeaves() internal {
        _lock(vault, LOSER, 0);
        vm.prank(loserWallet);
        vault.requestWithdrawal(LOSER, uint128(DEPOSIT));
        vm.warp(block.timestamp + DELAY);
        _stamp(vault, uint64(block.timestamp));
        vm.prank(loserWallet);
        vault.withdraw(LOSER);
    }

    function test_a_loss_its_miner_no_longer_holds_is_paid_out_of_what_was_left_to_burn() public {
        Results.Payout[] memory payouts = _posted(40e9, -25e9);
        _loserLeaves();
        vm.warp(block.timestamp + WAIT);
        uint256 owed = vault.owed();

        vm.expectEmit();
        emit Results.LossShort(MARKET, LOSER, 25e9);
        vault.finish(MARKET, payouts);

        assertEq(_has(vault, WINNER), DEPOSIT + 40e9);
        assertEq(vault.toBurn(), SUBSIDY - 40e9);
        assertEq(vault.owed(), owed);
    }

    function _postedWithMoreGainsThanThePool() internal returns (Results.Payout[] memory payouts) {
        payouts = new Results.Payout[](3);
        payouts[0] = Results.Payout(WINNER, 45e9);
        payouts[1] = Results.Payout(LOSER, -25e9);
        payouts[2] = Results.Payout(FLAT, 15e9);
        Markets.Consent[] memory consents = _signed(MARKET, LOSER, LIMIT);
        vm.prank(settler);
        vault.postResult(MARKET, payouts, consents);
    }

    function test_a_result_whose_losses_were_not_collected_is_not_paid_for_thirty_days() public {
        Results.Payout[] memory payouts = _postedWithMoreGainsThanThePool();
        _loserLeaves();
        vm.warp(block.timestamp + WAIT + 30 days - DELAY - 1);

        vm.expectRevert(Results.LossesNotCollected.selector);
        vault.finish(MARKET, payouts);

        assertTrue(vault.stateOf(MARKET) == Markets.State.Posted);
        assertEq(_has(vault, WINNER), DEPOSIT);
    }

    function test_after_thirty_days_gains_are_scaled_down_to_what_was_collected() public {
        Results.Payout[] memory payouts = _postedWithMoreGainsThanThePool();
        _loserLeaves();
        vm.warp(block.timestamp + WAIT + 30 days);
        uint256 owed = vault.owed();

        vm.prank(stranger);
        vault.finish(MARKET, payouts);

        assertTrue(vault.stateOf(MARKET) == Markets.State.Final);
        assertEq(_has(vault, WINNER), DEPOSIT + 45e9 * SUBSIDY / 60e9);
        assertEq(_has(vault, FLAT), DEPOSIT + 15e9 * SUBSIDY / 60e9);
        assertEq(vault.toBurn(), 0);
        assertEq(vault.owed(), owed);
    }

    function test_the_owner_corrects_a_result_whose_losses_were_not_collected_and_it_is_paid_after_its_wait() public {
        Results.Payout[] memory payouts = _postedWithMoreGainsThanThePool();
        _loserLeaves();
        vm.warp(block.timestamp + WAIT);
        Results.Payout[] memory corrected = new Results.Payout[](2);
        corrected[0] = Results.Payout(WINNER, 40e9);
        corrected[1] = Results.Payout(FLAT, 10e9);

        vm.startPrank(owner);
        vault.flag(MARKET, 0, bytes32(0));
        vault.correct(MARKET, corrected, new Markets.Consent[](0));
        vm.stopPrank();
        vm.warp(block.timestamp + WAIT);
        vault.finish(MARKET, corrected);

        assertEq(_has(vault, WINNER), DEPOSIT + 40e9);
        assertEq(_has(vault, FLAT), DEPOSIT + 10e9);
        assertEq(payouts.length, 3);
    }

    function test_the_thirty_days_start_again_when_a_pause_is_lifted() public {
        Results.Payout[] memory payouts = _postedWithMoreGainsThanThePool();
        _loserLeaves();
        vm.prank(pauser);
        vault.pauseMarket(MARKET);
        vm.warp(block.timestamp + WAIT + 60 days);
        vm.prank(owner);
        vault.unpauseMarket(MARKET);

        vm.expectRevert(Results.LossesNotCollected.selector);
        vault.finish(MARKET, payouts);
        vm.prank(pauser);
        vault.pause();
        vm.warp(block.timestamp + 60 days);
        vm.prank(owner);
        vault.unpause();
        vm.warp(block.timestamp + 30 days - 1);
        vm.expectRevert(Results.LossesNotCollected.selector);
        vault.finish(MARKET, payouts);
        vm.warp(block.timestamp + 1);
        vault.finish(MARKET, payouts);

        assertTrue(vault.stateOf(MARKET) == Markets.State.Final);
    }

    function test_a_result_confirmed_late_waits_thirty_days_again_before_a_scaled_payout() public {
        Results.Payout[] memory payouts = _postedWithMoreGainsThanThePool();
        _loserLeaves();
        vm.startPrank(owner);
        vault.flag(MARKET, 0, bytes32(0));
        vm.warp(block.timestamp + WAIT + 45 days);
        vault.confirm(MARKET);
        vm.stopPrank();

        vm.expectRevert(Results.LossesNotCollected.selector);
        vault.finish(MARKET, payouts);
        vm.warp(block.timestamp + 30 days);
        vault.finish(MARKET, payouts);

        assertTrue(vault.stateOf(MARKET) == Markets.State.Final);
    }

    function test_a_result_confirmed_after_its_wait_with_every_loss_collected_is_paid_at_once() public {
        Results.Payout[] memory payouts = _posted(40e9, -25e9);
        vm.startPrank(owner);
        vault.flag(MARKET, 0, bytes32(0));
        vm.warp(block.timestamp + WAIT + 45 days);
        vault.confirm(MARKET);
        vm.stopPrank();

        vault.finish(MARKET, payouts);

        assertEq(_has(vault, WINNER), DEPOSIT + 40e9);
    }

    function test_a_loss_is_still_collected_from_a_miner_past_its_exit() public {
        vm.prank(loserWallet);
        vault.requestExit(LOSER);
        vm.warp(block.timestamp + 90 days);
        vault.exit(LOSER);
        Results.Payout[] memory payouts = _posted(40e9, -25e9);
        vm.warp(block.timestamp + WAIT);

        vault.finish(MARKET, payouts);

        assertEq(_has(vault, LOSER), DEPOSIT - 25e9);
        assertEq(_has(vault, WINNER), DEPOSIT + 40e9);
    }

    function test_a_miner_with_no_gain_or_loss_is_unlocked_by_the_next_post_of_locks() public {
        Results.Payout[] memory payouts = _posted(40e9, -25e9);
        vm.warp(block.timestamp + WAIT);
        vault.finish(MARKET, payouts);

        _lock(vault, FLAT, 0);

        assertEq(vault.free(FLAT), DEPOSIT);
        assertEq(vault.locked(FLAT), 0);
    }

    function test_what_is_left_of_a_pool_is_burned_and_no_longer_owed() public {
        Results.Payout[] memory payouts = _posted(40e9, -25e9);
        vm.warp(block.timestamp + WAIT);
        vault.finish(MARKET, payouts);
        uint256 held = _held(address(vault));
        uint256 owed = vault.owed();

        vault.burn();

        assertEq(_held(address(vault)), held - 35e9);
        assertEq(vault.owed(), owed - 35e9);
        assertEq(vault.house(), HOUSE - SUBSIDY);
        vm.expectRevert(Results.NothingToBurn.selector);
        vault.burn();
    }

    function test_a_result_names_at_most_256_miners() public {
        Results.Payout[] memory payouts = new Results.Payout[](257);
        for (uint256 index = 0; index < payouts.length; index++) {
            payouts[index] = Results.Payout(bytes32(index + 100), 0);
        }

        _refused(payouts, new Markets.Consent[](0), Results.TooManyPayouts.selector);
    }
}
