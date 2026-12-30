// SPDX-License-Identifier: MIT
pragma solidity 0.8.24;

import {Markets} from "../src/Markets.sol";
import {Oversight} from "../src/Oversight.sol";
import {Results} from "../src/Results.sol";
import {Roles} from "../src/Roles.sol";
import {ChainTest} from "./ChainTest.sol";
import {Vault} from "../src/Vault.sol";

contract OversightTest is ChainTest {
    bytes16 constant MARKET = bytes16(keccak256("market"));
    bytes32 constant WINNER = bytes32(uint256(1));
    bytes32 constant LOSER = bytes32(uint256(2));
    bytes32 constant VALIDATOR = bytes32(uint256(3));
    bytes32 constant COMPUTED = keccak256("what the validator computed");
    uint16 constant VALIDATOR_UID = 38;
    uint16 constant MINER_UID = 195;
    uint128 constant SUBSIDY = 50e9;
    uint128 constant LIMIT = 30e9;
    uint256 constant HOUSE = 200e9;

    Vault vault;
    address validatorWallet = makeAddr("validator wallet");
    address loserWallet = makeAddr("loser wallet");
    Results.Payout[] posted;

    function setUp() public {
        _startChain();
        vault = _newVault();
        staking.give(address(vault), vaultHotkey, HOUSE);
        vm.prank(settler);
        vault.openMarket(MARKET, SUBSIDY);
        _join(WINNER, makeAddr("winner wallet"), 10e9);
        _join(LOSER, loserWallet, LIMIT);
        _link(vault, VALIDATOR, validatorWallet);
        metagraph.register(VALIDATOR_UID, VALIDATOR, true);
        metagraph.register(MINER_UID, LOSER, false);
        posted.push(Results.Payout(WINNER, 40e9));
        posted.push(Results.Payout(LOSER, -25e9));
    }

    function _join(bytes32 hotkey, address from, uint128 locked) internal {
        _link(vault, hotkey, from);
        _deposit(vault, hotkey, from, DEPOSIT);
        _lock(vault, hotkey, locked);
    }

    function _signed() internal returns (Markets.Consent[] memory consents) {
        consents = new Markets.Consent[](1);
        consents[0] = _consent(vault, MARKET, LOSER, LIMIT, 1);
    }

    function _post() internal {
        Markets.Consent[] memory consents = _signed();
        vm.prank(settler);
        vault.postResult(MARKET, posted, consents);
    }

    function _flagged() internal {
        _post();
        vm.prank(validatorWallet);
        vault.flag(MARKET, VALIDATOR_UID, COMPUTED);
    }

    function _corrected() internal pure returns (Results.Payout[] memory payouts) {
        payouts = new Results.Payout[](2);
        payouts[0] = Results.Payout(WINNER, 15e9);
        payouts[1] = Results.Payout(LOSER, -5e9);
    }

    function test_a_validators_flag_freezes_a_posted_result() public {
        _flagged();
        vm.warp(block.timestamp + WAIT);

        vm.expectRevert(Results.NotPosted.selector);
        vault.finish(MARKET, posted);

        assertTrue(vault.stateOf(MARKET) == Markets.State.Flagged);
        assertEq(vault.locked(LOSER), LIMIT);
        assertEq(_has(vault, LOSER), DEPOSIT);
    }

    function test_a_flag_comes_from_the_wallet_of_a_hotkey_with_a_validator_permit() public {
        _post();

        vm.prank(loserWallet);
        vm.expectRevert(Oversight.NotAValidator.selector);
        vault.flag(MARKET, MINER_UID, COMPUTED);
        vm.prank(loserWallet);
        vm.expectRevert(Oversight.NotAValidator.selector);
        vault.flag(MARKET, VALIDATOR_UID, COMPUTED);
        vm.prank(stranger);
        vm.expectRevert(Oversight.NotAValidator.selector);
        vault.flag(MARKET, 7, COMPUTED);

        assertTrue(vault.stateOf(MARKET) == Markets.State.Posted);
    }

    function test_a_flag_carries_a_result_other_than_the_posted_one_on_a_result_that_is_posted() public {
        vm.startPrank(validatorWallet);
        vm.expectRevert(Results.NotPosted.selector);
        vault.flag(MARKET, VALIDATOR_UID, COMPUTED);
        vm.stopPrank();
        _post();
        (bytes32 hash,,) = vault.resultOf(MARKET);

        vm.prank(validatorWallet);
        vm.expectRevert(Oversight.SameAsPosted.selector);
        vault.flag(MARKET, VALIDATOR_UID, hash);
    }

    function test_only_the_owner_decides_a_flagged_result() public {
        _flagged();

        vm.startPrank(settler);
        vm.expectRevert(Roles.NotTheOwner.selector);
        vault.confirm(MARKET);
        vm.expectRevert(Roles.NotTheOwner.selector);
        vault.correct(MARKET, posted, new Markets.Consent[](0));
        vm.expectRevert(Roles.NotTheOwner.selector);
        vault.void(MARKET);
        vm.stopPrank();
    }

    function test_a_confirmed_result_is_paid_and_cannot_be_flagged_again() public {
        _flagged();
        vm.prank(owner);
        vault.confirm(MARKET);

        vm.prank(validatorWallet);
        vm.expectRevert(Oversight.AlreadyDecided.selector);
        vault.flag(MARKET, VALIDATOR_UID, COMPUTED);
        vm.warp(block.timestamp + WAIT);
        vault.finish(MARKET, posted);

        assertEq(_has(vault, WINNER), DEPOSIT + 40e9);
        assertEq(_has(vault, LOSER), DEPOSIT - 25e9);
    }

    function test_a_corrected_result_replaces_the_posted_one_and_waits_again() public {
        _flagged();
        vm.warp(block.timestamp + WAIT);
        Markets.Consent[] memory consents = _signed();
        vm.prank(owner);
        vault.correct(MARKET, _corrected(), consents);

        vm.expectRevert(Results.WaitNotOver.selector);
        vault.finish(MARKET, _corrected());
        vm.warp(block.timestamp + WAIT);
        vm.expectRevert(Results.NotThePostedResult.selector);
        vault.finish(MARKET, posted);
        vault.finish(MARKET, _corrected());

        assertEq(_has(vault, WINNER), DEPOSIT + 15e9);
        assertEq(_has(vault, LOSER), DEPOSIT - 5e9);
    }

    function test_a_correction_is_held_to_the_same_limits_as_any_result() public {
        _flagged();
        Results.Payout[] memory payouts = _corrected();
        payouts[1].amount = -int128(LIMIT) - 1;
        Markets.Consent[] memory consents = _signed();

        vm.startPrank(owner);
        vm.expectRevert(Results.AboveTheSignedLimit.selector);
        vault.correct(MARKET, payouts, consents);
        vm.expectRevert(Results.LossNotSigned.selector);
        vault.correct(MARKET, _corrected(), new Markets.Consent[](0));
        vm.stopPrank();
    }

    function test_the_owner_can_freeze_its_own_decision_and_correct_it() public {
        _flagged();
        Markets.Consent[] memory consents = _signed();
        vm.startPrank(owner);
        vault.confirm(MARKET);
        vault.flag(MARKET, 0, bytes32(0));
        vault.correct(MARKET, _corrected(), consents);
        vm.stopPrank();
        vm.warp(block.timestamp + WAIT);

        vault.finish(MARKET, _corrected());

        assertEq(_has(vault, WINNER), DEPOSIT + 15e9);
    }

    function test_a_voided_market_takes_nothing_from_any_miner_and_returns_its_subsidy() public {
        _flagged();
        uint256 owed = vault.owed();

        vm.prank(owner);
        vault.void(MARKET);
        _lock(vault, LOSER, 0);

        assertTrue(vault.stateOf(MARKET) == Markets.State.Voided);
        assertEq(_has(vault, WINNER), DEPOSIT);
        assertEq(vault.free(LOSER), DEPOSIT);
        assertEq(vault.poolOf(MARKET), 0);
        assertEq(vault.house(), HOUSE);
        assertEq(vault.owed(), owed - SUBSIDY);
    }

    function test_an_open_market_can_be_voided_and_a_voided_one_takes_nothing_more() public {
        vm.startPrank(owner);
        vault.void(MARKET);
        vm.expectRevert(Oversight.AlreadyOver.selector);
        vault.void(MARKET);
        vm.stopPrank();
        Markets.Consent[] memory consents = _signed();

        vm.prank(settler);
        vm.expectRevert(Markets.MarketNotOpen.selector);
        vault.postResult(MARKET, posted, consents);
    }

    function test_a_final_market_cannot_be_voided() public {
        _post();
        vm.warp(block.timestamp + WAIT);
        vault.finish(MARKET, posted);

        vm.prank(owner);
        vm.expectRevert(Oversight.AlreadyOver.selector);
        vault.void(MARKET);
    }

    function test_a_validator_flags_only_before_the_result_can_be_paid() public {
        _post();
        vm.warp(block.timestamp + WAIT);

        vm.prank(validatorWallet);
        vm.expectRevert(Oversight.WaitIsOver.selector);
        vault.flag(MARKET, VALIDATOR_UID, COMPUTED);
        vault.finish(MARKET, posted);

        assertTrue(vault.stateOf(MARKET) == Markets.State.Final);
    }

    function test_anyone_voids_a_flagged_market_ninety_days_after_its_flag() public {
        vm.warp(block.timestamp + 60 days);
        _flagged();
        vm.warp(block.timestamp + 90 days - 1);
        vm.prank(stranger);
        vm.expectRevert(Oversight.NotAbandoned.selector);
        vault.voidAbandoned(MARKET);
        vm.warp(block.timestamp + 1);

        vm.prank(stranger);
        vault.voidAbandoned(MARKET);

        assertTrue(vault.stateOf(MARKET) == Markets.State.Voided);
        assertEq(_has(vault, LOSER), DEPOSIT);
        assertEq(vault.house(), HOUSE);
    }

    function test_a_paid_market_is_never_voided_as_abandoned() public {
        _post();
        vm.warp(block.timestamp + WAIT);
        vault.finish(MARKET, posted);
        vm.warp(block.timestamp + 90 days);

        vm.expectRevert(Oversight.NotAbandoned.selector);
        vault.voidAbandoned(MARKET);
    }

    function test_a_result_that_is_posted_is_not_voided_as_abandoned() public {
        _post();
        vm.warp(block.timestamp + 90 days);

        vm.prank(loserWallet);
        vm.expectRevert(Oversight.NotAbandoned.selector);
        vault.voidAbandoned(MARKET);
        vault.finish(MARKET, posted);

        assertEq(_has(vault, WINNER), DEPOSIT + 40e9);
    }

    function test_a_validator_still_flags_a_result_whose_wait_ran_out_under_a_pause() public {
        _post();
        vm.prank(pauser);
        vault.pause();
        vm.warp(block.timestamp + WAIT + 1 days);

        vm.prank(validatorWallet);
        vault.flag(MARKET, VALIDATOR_UID, COMPUTED);
        vm.prank(owner);
        vault.unpause();

        vm.expectRevert(Results.NotPosted.selector);
        vault.finish(MARKET, posted);
    }

    function test_anyone_voids_a_market_with_no_result_ninety_days_after_it_opened() public {
        vm.warp(block.timestamp + 90 days - 1);
        vm.expectRevert(Oversight.NotAbandoned.selector);
        vault.voidAbandoned(MARKET);
        vm.warp(block.timestamp + 1);

        vm.prank(stranger);
        vault.voidAbandoned(MARKET);

        assertTrue(vault.stateOf(MARKET) == Markets.State.Voided);
    }
}
