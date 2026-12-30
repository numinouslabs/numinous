// SPDX-License-Identifier: MIT
pragma solidity 0.8.24;

import {Test} from "forge-std/Test.sol";

import {Accounts} from "../src/Accounts.sol";
import {Markets} from "../src/Markets.sol";
import {Vault} from "../src/Vault.sol";
import {ADDRESS_MAPPING, METAGRAPH, NEURON, SR25519, STAKING} from "../src/Precompiles.sol";
import {AddressMappingMock, MetagraphMock, NeuronMock, Sr25519Mock, StakingMock} from "./mocks/ChainMocks.sol";

abstract contract ChainTest is Test {
    uint16 constant NETUID = 6;
    bytes32 constant HOTKEY = keccak256("miner hotkey");
    bytes32 constant R = keccak256("r");
    bytes32 constant S = keccak256("s");
    uint64 constant DELAY = 24 hours;
    uint64 constant ESCAPE = 7 days;
    uint64 constant WAIT = 2 days;
    uint256 constant HOLDING_LIMIT = 1_000_000e9;
    uint128 constant MAX_SUBSIDY = 1_000e9;
    uint256 constant DAILY_CAP = 1_000_000e9;
    uint128 constant MINIMUM = 1e9;
    uint256 constant DEPOSIT = 100e9;

    StakingMock staking = StakingMock(address(STAKING));
    Sr25519Mock sr25519 = Sr25519Mock(address(SR25519));
    MetagraphMock metagraph = MetagraphMock(address(METAGRAPH));
    NeuronMock neuron = NeuronMock(address(NEURON));
    address owner = makeAddr("owner");
    address settler = makeAddr("settler");
    address pauser = makeAddr("pauser");
    bytes32 vaultHotkey;
    address wallet = makeAddr("wallet");
    address stranger = makeAddr("stranger");

    function _startChain() internal {
        vm.etch(address(ADDRESS_MAPPING), address(new AddressMappingMock()).code);
        vm.etch(address(SR25519), address(new Sr25519Mock()).code);
        vm.etch(address(STAKING), address(new StakingMock()).code);
        vm.etch(address(METAGRAPH), address(new MetagraphMock()).code);
        vm.etch(address(NEURON), address(new NeuronMock()).code);
        vm.warp(1_800_000_000);
    }

    function _settings() internal pure returns (Vault.Settings memory) {
        return Vault.Settings(DELAY, MINIMUM, HOLDING_LIMIT, MAX_SUBSIDY, DAILY_CAP, WAIT);
    }

    function _newVault() internal returns (Vault vault) {
        vault = new Vault(Vault.Keys(owner, settler, pauser), NETUID, _settings());
        vaultHotkey = vault.vaultHotkey();
    }

    function _stamp(Vault vault, uint64 until) internal {
        vm.prank(settler);
        vault.postLocks(until, 0, bytes32(0), new Markets.Lock[](0));
    }

    function _link(Accounts vault, bytes32 hotkey, address as_) internal {
        sr25519.sign(vault.linkMessage(hotkey, as_), hotkey, R, S);
        vm.prank(as_);
        vault.link(hotkey, R, S);
    }

    function _deposit(Accounts vault, bytes32 hotkey, address from, uint256 amount) internal {
        staking.give(from, vaultHotkey, amount);
        vm.startPrank(from);
        staking.approve(address(vault), NETUID, amount);
        vault.deposit(hotkey, amount);
        vm.stopPrank();
    }

    function _consent(Markets vault, bytes16 market, bytes32 hotkey, uint128 limit, uint64 seenVersion)
        internal
        returns (Markets.Consent memory consent)
    {
        consent = Markets.Consent(limit, seenVersion, uint64(block.timestamp), keccak256("shares"), R, S);
        sr25519.sign(vault.tradeMessage(market, consent), hotkey, R, S);
    }

    function _lock(Markets vault, bytes32 hotkey, uint128 locked) internal {
        Markets.Lock[] memory locks = new Markets.Lock[](1);
        locks[0] = Markets.Lock(hotkey, locked);
        uint64 number = vault.tradesPosted();
        bytes32 hash = vault.tradesHash();
        vm.prank(settler);
        vault.postLocks(uint64(block.timestamp), number, hash, locks);
    }

    function _has(Accounts vault, bytes32 hotkey) internal view returns (uint256) {
        return vault.free(hotkey) + vault.locked(hotkey);
    }

    function _held(address holder) internal view returns (uint256) {
        return staking.getStake(vaultHotkey, ADDRESS_MAPPING.addressMapping(holder), NETUID);
    }
}
