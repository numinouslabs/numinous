// SPDX-License-Identifier: MIT
pragma solidity 0.8.24;

import {Accounts} from "./Accounts.sol";
import {Markets} from "./Markets.sol";
import {Oversight} from "./Oversight.sol";
import {Results} from "./Results.sol";
import {Roles} from "./Roles.sol";

contract Vault is Oversight {
    struct Keys {
        address owner;
        address settler;
        address pauser;
    }

    struct Settings {
        uint64 withdrawalDelay;
        uint128 minimumWithdrawal;
        uint256 holdingLimit;
        uint128 maxSubsidy;
        uint256 dailyCap;
        uint64 resultWait;
    }

    constructor(Keys memory keys, uint16 netuid_, Settings memory settings)
        payable
        Roles(keys.owner, keys.settler, keys.pauser)
        Accounts(netuid_, settings.withdrawalDelay, settings.minimumWithdrawal, settings.holdingLimit)
        Markets(settings.maxSubsidy, settings.dailyCap)
        Results(settings.resultWait)
    {}
}
