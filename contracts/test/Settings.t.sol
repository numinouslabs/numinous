// SPDX-License-Identifier: MIT
pragma solidity 0.8.24;

import {Accounts} from "../src/Accounts.sol";
import {Markets} from "../src/Markets.sol";
import {Results} from "../src/Results.sol";
import {Roles} from "../src/Roles.sol";
import {Vault} from "../src/Vault.sol";
import {ChainTest} from "./ChainTest.sol";

contract SettingsTest is ChainTest {
    bytes16 constant MARKET = bytes16(keccak256("market"));
    bytes32 constant OTHER_HOTKEY = keccak256("other miner hotkey");
    uint128 constant SUBSIDY = 50e9;
    uint256 constant HOUSE = 200e9;

    Vault vault;

    function setUp() public {
        _startChain();
        vault = _newVault();
        staking.give(address(vault), vaultHotkey, HOUSE);
        _link(vault, HOTKEY, wallet);
        _deposit(vault, HOTKEY, wallet, DEPOSIT);
        vm.prank(settler);
        vault.openMarket(MARKET, SUBSIDY);
    }

    function _lock(uint128 locked) internal {
        _lock(vault, HOTKEY, locked);
    }

    function test_a_deposit_is_refused_when_the_vault_would_hold_more_than_its_limit() public {
        vm.prank(owner);
        vault.setHoldingLimit(HOUSE + DEPOSIT + 10e9);
        staking.give(wallet, vaultHotkey, 20e9);
        vm.startPrank(wallet);
        staking.approve(address(vault), NETUID, 20e9);

        vm.expectRevert(Accounts.AboveTheHoldingLimit.selector);
        vault.deposit(HOTKEY, 10e9 + 1);
        vault.deposit(HOTKEY, 10e9);
        vm.stopPrank();

        assertEq(vault.free(HOTKEY), DEPOSIT + 10e9);
    }

    function test_a_market_does_not_open_above_the_maximum_subsidy() public {
        vm.prank(owner);
        vault.setMaxSubsidy(SUBSIDY);

        vm.startPrank(settler);
        vm.expectRevert(Markets.AboveTheMaxSubsidy.selector);
        vault.openMarket(bytes16(keccak256("large")), SUBSIDY + 1);
        vault.openMarket(bytes16(keccak256("at the cap")), SUBSIDY);
        vm.stopPrank();
    }

    function test_the_subsidies_of_a_day_stay_within_the_daily_cap_and_the_count_starts_again_the_next_day() public {
        vm.prank(owner);
        vault.setDailyCap(SUBSIDY + 60e9);

        vm.startPrank(settler);
        vault.openMarket(bytes16(keccak256("second")), 60e9);
        vm.expectRevert(Markets.AboveTheDailyCap.selector);
        vault.openMarket(bytes16(keccak256("third")), 1);
        vm.warp(block.timestamp + 1 days);
        vault.openMarket(bytes16(keccak256("third")), 60e9);
        vm.stopPrank();

        assertEq(vault.poolOf(bytes16(keccak256("third"))), 60e9);
    }

    function test_locks_do_not_use_the_daily_cap() public {
        vm.prank(owner);
        vault.setDailyCap(0);

        _lock(80e9);
        _lock(10e9);
        _lock(90e9);

        assertEq(vault.locked(HOTKEY), 90e9);
    }

    function test_the_gains_of_a_posted_result_count_towards_the_daily_cap() public {
        _lock(30e9);
        vm.prank(owner);
        vault.setDailyCap(35e9);
        vm.warp(block.timestamp + 1 days);
        Results.Payout[] memory payouts = new Results.Payout[](1);
        payouts[0] = Results.Payout(HOTKEY, 36e9);

        vm.startPrank(settler);
        vm.expectRevert(Markets.AboveTheDailyCap.selector);
        vault.postResult(MARKET, payouts, new Markets.Consent[](0));
        payouts[0].amount = 35e9;
        vault.postResult(MARKET, payouts, new Markets.Consent[](0));
        vm.stopPrank();

        assertTrue(vault.stateOf(MARKET) == Markets.State.Posted);
    }

    function test_only_the_owner_changes_a_setting() public {
        vm.startPrank(settler);
        vm.expectRevert(Roles.NotTheOwner.selector);
        vault.setHoldingLimit(1);
        vm.expectRevert(Roles.NotTheOwner.selector);
        vault.setMaxSubsidy(1);
        vm.expectRevert(Roles.NotTheOwner.selector);
        vault.setDailyCap(1);
        vm.expectRevert(Roles.NotTheOwner.selector);
        vault.setWithdrawalDelay(2 hours);
        vm.expectRevert(Roles.NotTheOwner.selector);
        vault.setResultWait(1 days);
        vm.expectRevert(Roles.NotTheOwner.selector);
        vault.setMinimumWithdrawal(1);
        vm.stopPrank();
    }

    function test_the_delays_and_the_minimum_stay_within_their_bounds() public {
        vm.startPrank(owner);
        vm.expectRevert(Accounts.OutOfBounds.selector);
        vault.setWithdrawalDelay(1 hours - 1);
        vm.expectRevert(Accounts.OutOfBounds.selector);
        vault.setWithdrawalDelay(7 days + 1);
        vm.expectRevert(Accounts.OutOfBounds.selector);
        vault.setResultWait(12 hours - 1);
        vm.expectRevert(Accounts.OutOfBounds.selector);
        vault.setResultWait(14 days + 1);
        vm.expectRevert(Accounts.OutOfBounds.selector);
        vault.setMinimumWithdrawal(0);
        vm.expectRevert(Accounts.OutOfBounds.selector);
        vault.setMinimumWithdrawal(100e9 + 1);
        vault.setWithdrawalDelay(1 hours);
        vault.setResultWait(14 days);
        vault.setMinimumWithdrawal(100e9);
        vm.stopPrank();

        assertEq(vault.withdrawalDelay(), 1 hours);
        assertEq(vault.resultWait(), 14 days);
    }

    function test_a_vault_is_not_deployed_with_a_delay_out_of_bounds() public {
        Vault.Settings memory settings = _settings();
        settings.resultWait = 1 hours;

        vm.expectRevert(Accounts.OutOfBounds.selector);
        new Vault(Vault.Keys(owner, settler, pauser), NETUID, settings);
    }

    function test_a_changed_delay_and_minimum_apply_to_the_next_request_only() public {
        vm.prank(wallet);
        vault.requestWithdrawal(HOTKEY, 2e9);
        vm.startPrank(owner);
        vault.setWithdrawalDelay(7 days);
        vault.setMinimumWithdrawal(5e9);
        vm.stopPrank();

        vm.warp(block.timestamp + DELAY);
        _stamp(vault, uint64(block.timestamp));
        vm.startPrank(wallet);
        vault.withdraw(HOTKEY);
        vm.expectRevert(Accounts.BelowTheMinimum.selector);
        vault.requestWithdrawal(HOTKEY, 5e9 - 1);
        vault.requestWithdrawal(HOTKEY, 5e9);
        vm.stopPrank();

        (,, uint64 readyAt) = vault.withdrawalOf(HOTKEY);
        assertEq(_held(wallet), 2e9);
        assertEq(readyAt, block.timestamp + 7 days);
    }

    function test_a_shorter_withdrawal_delay_does_not_bring_a_pending_request_forward() public {
        vm.prank(wallet);
        vault.requestWithdrawal(HOTKEY, 2e9);
        vm.prank(owner);
        vault.setWithdrawalDelay(1 hours);
        vm.warp(block.timestamp + 1 hours);
        _stamp(vault, uint64(block.timestamp));

        vm.prank(wallet);
        vm.expectRevert(Accounts.WithdrawalNotReady.selector);
        vault.withdraw(HOTKEY);
    }

    function test_a_changed_result_wait_applies_to_the_next_result_only() public {
        _lock(30e9);
        Results.Payout[] memory payouts = new Results.Payout[](1);
        payouts[0] = Results.Payout(HOTKEY, -20e9);
        Markets.Consent[] memory consents = new Markets.Consent[](1);
        consents[0] = _consent(vault, MARKET, HOTKEY, 30e9, 1);
        vm.prank(settler);
        vault.postResult(MARKET, payouts, consents);
        vm.prank(owner);
        vault.setResultWait(12 hours);

        vm.warp(block.timestamp + 12 hours);
        vm.expectRevert(Results.WaitNotOver.selector);
        vault.finish(MARKET, payouts);
        vm.warp(block.timestamp + WAIT - 12 hours);
        vault.finish(MARKET, payouts);

        assertEq(_has(vault, HOTKEY), DEPOSIT - 20e9);
    }

    function test_the_losses_of_a_posted_result_count_towards_the_daily_cap_apart_from_its_gains() public {
        _lock(30e9);
        vm.prank(owner);
        vault.setDailyCap(19e9);
        Results.Payout[] memory payouts = new Results.Payout[](1);
        payouts[0] = Results.Payout(HOTKEY, -20e9);
        Markets.Consent[] memory consents = new Markets.Consent[](1);
        consents[0] = _consent(vault, MARKET, HOTKEY, 30e9, 1);

        vm.startPrank(settler);
        vm.expectRevert(Markets.AboveTheDailyCap.selector);
        vault.postResult(MARKET, payouts, consents);
        payouts[0].amount = -19e9;
        vault.postResult(MARKET, payouts, consents);
        vm.stopPrank();

        assertEq(vault.lostOn(block.timestamp / 1 days), 19e9);
        assertEq(vault.gainedOn(block.timestamp / 1 days), 0);
    }

    function test_the_vault_is_deployed_with_its_keys_and_settings() public view {
        assertEq(vault.owner(), owner);
        assertEq(vault.settler(), settler);
        assertEq(vault.pauser(), pauser);
        assertEq(vault.netuid(), NETUID);
        assertEq(vault.vaultHotkey(), vaultHotkey);
        assertEq(vault.withdrawalDelay(), DELAY);
        assertEq(vault.minimumWithdrawal(), MINIMUM);
        assertEq(vault.holdingLimit(), HOLDING_LIMIT);
        assertEq(vault.maxSubsidy(), MAX_SUBSIDY);
        assertEq(vault.dailyCap(), DAILY_CAP);
        assertEq(vault.resultWait(), WAIT);
    }

    function test_the_vault_registers_a_hotkey_nobody_holds_a_key_for_when_it_is_deployed() public {
        vm.roll(1_000);
        Vault fresh = new Vault(Vault.Keys(owner, settler, pauser), NETUID, _settings());

        bytes32 derived = sha256(
            abi.encodePacked("numinous vault hotkey", block.chainid, address(fresh), blockhash(block.number - 1))
        );
        assertEq(fresh.vaultHotkey(), derived);
        assertEq(neuron.registeredBy(NETUID, derived), address(fresh));
        assertNotEq(fresh.vaultHotkey(), vault.vaultHotkey());
    }

    function test_only_the_owner_registers_the_vaults_hotkey_again() public {
        vm.prank(settler);
        vm.expectRevert(Roles.NotTheOwner.selector);
        vault.register();

        vm.prank(owner);
        vault.register();
    }

    function test_subsidies_and_gains_are_counted_apart() public {
        _lock(30e9);
        vm.prank(owner);
        vault.setDailyCap(SUBSIDY);
        Results.Payout[] memory payouts = new Results.Payout[](1);
        payouts[0] = Results.Payout(HOTKEY, int128(SUBSIDY));

        vm.prank(settler);
        vault.postResult(MARKET, payouts, new Markets.Consent[](0));

        assertEq(vault.subsidisedOn(block.timestamp / 1 days), SUBSIDY);
        assertEq(vault.gainedOn(block.timestamp / 1 days), SUBSIDY);
    }

    function test_a_free_balance_below_the_minimum_can_be_withdrawn_whole() public {
        vm.prank(owner);
        vault.setMinimumWithdrawal(100e9);
        _lock(40e9);

        vm.startPrank(wallet);
        vm.expectRevert(Accounts.BelowTheMinimum.selector);
        vault.requestWithdrawal(HOTKEY, 59e9);
        vm.expectRevert(Accounts.BelowTheMinimum.selector);
        vault.requestWithdrawal(HOTKEY, 0);
        vault.requestWithdrawal(HOTKEY, 60e9);
        vm.stopPrank();

        (uint128 amount,,) = vault.withdrawalOf(HOTKEY);
        assertEq(amount, 60e9);
    }

    function test_the_vault_holds_the_tao_its_registration_is_paid_with() public {
        vm.deal(stranger, 1 ether);

        vm.prank(stranger);
        (bool sent,) = address(vault).call{value: 1 ether}("");

        assertTrue(sent);
        assertEq(address(vault).balance, 1 ether);
    }
}
