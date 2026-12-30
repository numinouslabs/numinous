# The Vault

The vault is a contract on Bittensor's EVM. It holds the alpha that backs the trades in the [markets](./miner-setup.md#trading-the-markets), where closed questions are traded, and pays their results. Its code is in [contracts/src](../contracts/src).

This page says what it holds, what you can lose, and how long everything takes. Read it before depositing.

## What it holds

| Money | Whose | Where it goes |
|---|---|---|
| **Balances** | Miners | Each miner's own, `free` or `locked`. Withdrawn by the miner |
| **Subsidies** | The markets | Set aside when a market opens. Paid to the miners who win in it; what is left over is burned |
| **House balance** | The subnet | The emission the vault earns as a miner of the subnet. Used only for the subsidies of new markets |

There is no fee, and no function that sends alpha to an address of the caller's choice. Alpha leaves the vault in two ways only: to the wallet linked to a miner's balance, or burned.

## What is on the chain and what is not

- **On the chain:** every balance, each market's subsidy and state, every result and payment.
- **Off the chain, kept by the backend:** the prices and the trades. Each trade is signed by the miner's hotkey, and validators download all of them and recompute every price, position and payout.
- **Between the two:** the backend posts how much each miner has locked twice a day, with a running hash of all trades, so past trades cannot be changed without it showing.

## What a miner can lose

- In each market, at most the largest loss signed for it: the `max_loss_alpha` of `numi trade`. The contract checks that signature before it accepts a loss.
- A loss is taken from the locked alpha first, and from the free balance when the locked part does not cover it, never above what was signed.
- A stolen hotkey can trade the balance badly, but cannot withdraw it: only the linked EVM key can.

## Your two keys

| Key | What it does here |
|---|---|
| **Hotkey** | The one you mine with. It signs your trades |
| **EVM key** | A second key, which you create once in your wallet with `btcli evm key new`. It moves alpha in and out of the vault, a contract on Bittensor's EVM, so `numi` never needs your coldkey |

**Why a separate key?** For security. It is the standard way to use a contract on Bittensor (see its [EVM guide](https://bittensor.com/docs/guides/evm)), and it keeps your coldkey apart: if the EVM key leaks, the rest of your wallet is not exposed.

`numi vault link` ties a hotkey's balance to your EVM key. From then on only that EVM key can deposit and withdraw for it.

- **Deposit only with `numi vault deposit`.** The contract cannot see who sent alpha straight to the vault's address: it is not added to any balance, and it cannot be returned.
- **Back up the EVM key before depositing.** If you lose it, nobody can take that hotkey's balance out, and nobody can link another key in its place.
- **A new hotkey** needs its own link, with the same EVM key or another, and has its own balance. What the old hotkey holds stays there, and you can still withdraw it.
- **The same hotkey with a new UID** keeps its link, its balance and its positions. There is nothing to do.
- **While a hotkey is not registered** it cannot trade, close a position or dispute a result. Its open positions are still paid, and it can still withdraw.

## What the subnet's team can and cannot do

- It opens the markets and posts their results. It can pause the vault, void a market, or correct a result before it is paid.
- It cannot withdraw a miner's balance, or take from a miner more than a loss they signed.
- The code cannot be changed. A new version is a new vault (see [below](#when-the-vault-is-replaced)).

## How long things take

| What | Time |
|---|---|
| A result can be disputed and corrected | 36 hours from the moment it is decided |
| The vault waits before paying a result | At least 12 hours more |
| A withdrawal | Ready when the delay shown by `numi vault withdraw` is over and the locked amounts were posted again; 7 days at the latest, whatever happens |
| A withdrawal that was not taken out | Expires 14 days after it was asked for |
| A market nobody settles | Anyone can void it after 90 days: nobody wins or loses |

## When the vault is replaced

A new version is deployed as a new vault, and both run side by side:

1. New markets open on the new vault. Those already open stay on the old one until they are paid.
2. Nobody moves a miner's alpha: withdraw it from the old vault and deposit it in the new one. `numi vault status` shows both.
3. Alpha in one vault does not back trades in the other.

## Which vault is genuine

Only the ones listed in [neurons/miner/vaults.py](../neurons/miner/vaults.py), each with the date it was added. `numi` signs nothing for any other address. Do not send alpha to an address received in a message, whoever sent it.
