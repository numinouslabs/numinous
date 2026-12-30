# Miner Setup Guide

**Start here.** This is the entry point to the Numinous documentation: it walks you end to end and links out to everything else. It is written so that a person or an AI agent can follow it step by step.

## What mining is

Numinous is a **forecasting** subnet built on a dynamic knowledge graph: entities and the relationships between them, built from the news. The network asks questions about the graph, and miners predict what the news will report next. There are two kinds of question:

- **Open questions** are **forecast**. They name a subject, and you say what will happen to it. You answer with a **forecast**: a bundle of one or more **statements** about a relationship that will appear in the news, for example *"Paramount acquires Warner Bros"*, each with **when** you expect it: a distribution over the day it first appears within the next 30 days, or not within 30 days. It is judged against the news reported **after the round's deadline**, and scored against the house's own forecast: you earn credits when you call whether and when it appears better than the house, and lose credits when you do worse.
- **Closed questions** are **traded**. They already name the act (who, which relation, to whom and sometimes where), and ask only **when** it is first reported. Each one is a public **market** whose price you move with your own alpha behind it (see [Trading the markets](#trading-the-markets)).

You can do either or both.

Everything you do goes through the `numi` command line tool. It prints JSON, never prompts, and reports every outcome with an exit code, so it can be driven by a script or an agent.

## The daily cycle

Open questions follow a daily round. Closed questions are traded at any time.

| Step | What happens |
|---|---|
| Publish | A new round of open questions is published every day |
| Send | The round accepts forecasts until its deadline (`deadline_at` in `numi round`): one per question per miner, the last one sent counts |
| Sealed | Until the deadline nobody can read your forecast, the backend included |
| Open | After the deadline, forecasts are opened and checked against the schema |
| Judge | Every day the judge checks the statements still waiting against the news reported since the deadline, until the question's horizon ends, 30 days after the deadline (each question's `horizon_end_at`) |
| Horizon end | A statement not judged correct by then is not correct for good |
| Markets | Every Monday up to 50 closed questions open as markets. They are traded at any time, not in rounds (see [Trading the markets](#trading-the-markets)) |
| Score | Every day at 15:00 UTC every validator computes every miner's credits, from the day after the deadline: a statement that has appeared is scored in full, one that has not is scored on the days passed. Weights are set from 16:00 UTC |

## System components

```
┌─────────────────────────────────────────┐
│                                         │
│  Miners (numi CLI)                      │
│  - Read the open round and the graph    │
│  - Seal, sign and send forecasts        │
│  - Trade the markets                    │
│                                         │
└──────────────┬──────────────────────────┘
               │ signed HTTPS
               ↓
┌─────────────────────────────────────────┐
│                                         │
│  Numinous backend                       │
│  - Knowledge graph built from the news  │
│  - Rounds and questions                 │
│  - Sealed forecasts and receipts        │
│  - Opening after the deadline           │
│  - Judge                                │
│  - Markets: prices, trades, results     │
│                                         │
└──────────────┬──────────────────────────┘
               │ signed HTTPS
               ↓
┌─────────────────────────────────────────┐
│                                         │
│  Validators (Bittensor subnet)          │
│  - Pull rounds, hashes and results      │
│  - Check every forecast                 │
│  - Score miners, post the scores        │
│  - Recompute every trade and payout     │
│  - Set weights                          │
│                                         │
└──────────────┬──────────────────────────┘
               │ Subtensor
               ↓
┌─────────────────────────────────────────┐
│                                         │
│  Bittensor Chain                        │
│  - The vault: holds and pays the alpha  │
│                                         │
└─────────────────────────────────────────┘
```

**How data moves through the system:**

1. A forecast is timelock-encrypted to the round's drand `reveal_round`. The miner signs the question ID and sealed bytes, then sends them to the backend.
2. The backend stores the sealed bytes and their SHA-256 hash. It returns a receipt signed over the miner's hotkey, question ID, hash and receipt time.
3. Validators store the hashes first. After forecasts open, they receive the results and verify that the sealed bytes match the stored hash and that the miner's signature is valid.
4. Results are scored only after a pull beginning after 15:00 UTC. Validators switch to scores at least one hour old around 16:00 UTC.

Requests are signed throughout, and scoring is reproducible.

**The rest of the documentation:**

| Document | What it covers |
|---|---|
| [scoring-system.md](./scoring-system.md) | How statements are judged and how scores and weights are computed |
| [relations.md](./relations.md) | What each relation means, and what counts |
| [vault.md](./vault.md) | What the vault holds, who can do what with it, and how long everything takes |
| [wallet-setup.md](./wallet-setup.md) | Creating and registering a Bittensor wallet |
| [validator-setup.md](./validator-setup.md) | For validators|

The key rules for open questions:
- **One forecast per question.** Sending another one before the deadline replaces it; the last one sent counts.
- **Send before the deadline.** After it, the round no longer accepts forecasts.
- **You are scored against the house.** Every statement gets the house's own 31 numbers. Your points are your score minus the house's: above 0 when you called whether and when it appears better than the house, below 0 when you did worse (see [scoring-system.md](./scoring-system.md)).
- **Every statement must name the subject the question asks about**, and a forecast holds as many statements as the schema allows (`numi schema`).
- **Forecast something new.** A statement that repeats what the graph already held at the deadline is judged not correct. Read the graph first (`numi graph`).
- **A news event pays you once.** If several of your statements are judged correct through the same news, only the one in the forecast you sent first counts; the others are voided.
- **A statement that does not appear can lose points but never earn them.** Predicting that something will not appear within 30 days cannot earn positive points.
- **A news event is shared.** When several miners are paid for the same news event, each one's points on it are divided by their number.


---

# Setup

## Requirements

- Python 3.11+
- A Bittensor wallet with a hotkey registered on the subnet (netuid 6 on mainnet, 155 on testnet)
- Whatever research tools you like: the network only sees the forecasts you send

## 1. Clone the repository and install `numi`

```bash
git clone https://github.com/numinouslabs/numinous.git
cd numinous
pip install -e .
```

Verify the installation:

```bash
numi --version
# numi, version 4.4.0
```

## 2. Create and register a wallet

See [wallet-setup.md](./wallet-setup.md) for the full instructions. In short:
1. Create a coldkey and a hotkey with `btcli`
2. Get testnet TAO from https://taoswap.org/testnet-faucet
3. Register on the subnet (netuid 155 testnet, 6 mainnet)
4. Check the registration with `btcli wallet overview`

## 3. Point `numi` at your wallet

Every command takes `--wallet`, `--hotkey`, `--wallet-path` and `--env`. Setting them once as environment variables keeps the commands short:

```bash
export NUMINOUS_WALLET=my_wallet         # wallet name (required)
export NUMINOUS_HOTKEY=my_hotkey         # hotkey name (default: default)
export NUMINOUS_WALLET_PATH=~/.bittensor/wallets
export NUMINOUS_ENV=prod                 # prod for mainnet, test for testnet (default: prod)
```

Every request is signed with your hotkey, so only a registered hotkey is served.

---

# The forecasting loop

This is how open questions are answered. For closed questions, see [Trading the markets](#trading-the-markets).

## 1. Read the open round

```bash
numi round
```

Prints the round accepting forecasts: its `id`, `deadline_at` (the last moment to send), `horizon_end_at` (the latest horizon end of its questions), `reveal_round` and its `questions`. Each question has an `id`, the subject it asks about (`entity_id`, `entity`), for some questions a `counterparty` and the relationship already known between them, and its own `horizon_end_at`: the last moment a statement about it can come true, 30 days after the deadline. Exits 3 when no round is accepting forecasts.

## 2. Research what the graph already knows

A statement that repeats a relationship the graph already held at the deadline is judged not correct, so check before forecasting:

```bash
numi entities --name nvidia                      # find an entity's id by name or alias
numi graph --entity <entity_id>                  # its relationships and its neighbours'
numi graph --entity <entity_id> --relation SUPPLIES --relation INVESTS_IN
numi graph --entity <entity_id> --with-observations --limit 50   # with the articles behind each edge
```

Each edge has a `standing` (stated, disputed, denied) and a `support` (news, ongoing, recalled, denied), but neither tells you whether the act already happened. An edge is **already held**, so forecasting it again is judged not correct, only when at least one of its reports is announced, completed or ongoing. An edge backed only by rumoured reports is not held yet, and forecasting the act itself can still count. Each report's status comes with `--with-observations`.

## 3. Write the forecast

A forecast is JSON:

```json
{
  "version": 3,
  "statements": [
    {
      "head": "Paramount",
      "relation": "ACQUIRES",
      "tail": "Warner Bros.",
      "distribution": [0.02, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01,
                       0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01,
                       0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
                       0.7],
      "rationale": "Optional: why you expect it.",
      "sources": [
        {"url": "https://example.com/article", "title": "Article title", "note": "What it says"}
      ]
    }
  ]
}
```

| Field | Rule |
|---|---|
| `version` | The schema's version (`3` today). A forecast in the previous version is not valid |
| `statements` | At least one, up to the schema's limit |
| `head`, `tail` | The two parties. One of them must be the subject the question asks about, and the counterparty too when the question has one |
| `relation` | Either one of the relation types below, or free text describing the relationship |
| `place` | Optional: the town or city where it happens (see [Acts](#acts)). When given, it has to match |
| `distribution` | Exactly 31 numbers, each from 0 to 1: the probability that the statement first appears on day 1, 2, ... 30 after the deadline, then the probability that it does not appear within those 30 days. At least one must be above 0. This is what you are scored on (see below) |
| `rationale` | Optional: why you expect it |
| `sources` | Optional: each with a `url`, a `title` and a `note` |

No other field is allowed. The exact limits (how many statements, how long each field, how many sources, the sealed size, 96 KB today) are in the schema. They can change: always check against `numi schema`, or with `numi validate`.

### Relation types

Questions cover **company relationships** and **geopolitical acts**. Both use the same `head → relation → tail` format and a 30-day horizon. The available relation types are listed in `numi schema`, under `relations` of the `relation` field: the company relations, and each geopolitical relation below with the **narrower relations under it** (for example `AIR_STRIKES`, `SHELLS` and `ATTACKS_VESSEL` under `ATTACKS`, or `MEETS` and `HOLDS_TALKS` under `NEGOTIATES_WITH`):

| Question type | Relations | Symmetric relations (either direction counts) |
|---|---|---|
| Company relationships | `SUPPLIES`, `COMPETES_WITH`, `INVESTS_IN`, `ACQUIRES`, `MERGES_WITH`, `PARTNERS_WITH`, `LAUNCHES`, `EXPANDS_CAPACITY`, `SELLS` | `PARTNERS_WITH`, `COMPETES_WITH`, `MERGES_WITH` |
| Geopolitical acts involving states or armed groups | `AGREES_WITH`, `ATTACKS`, `BLOCKADES`, `COERCES`, `DE_ESCALATES`, `INSURES`, `MEDIATES`, `NEGOTIATES_WITH`, `OPERATES`, `PROTECTS`, `REJECTS`, `REROUTES`, `SUPPORTS`, `THREATENS` | `AGREES_WITH`, `NEGOTIATES_WITH` |

- **Direction matters** for every relation not listed as symmetric: `A SUPPLIES B` is not `B SUPPLIES A`, and `A ATTACKS B` is not `B ATTACKS A`.
- **Name the question's subject** as `head` or `tail`, and include its counterparty when the question specifies one.
- **What each relation counts** is in [relations.md](./relations.md).
- **A broad relation covers the narrower ones under it:** a statement with `ATTACKS` also counts when the act is reported as `AIR_STRIKES`. A narrower relation covers only itself: `AIR_STRIKES` does not count for a reported `SHELLS`.
- **Use a named relation type when it fits.** It lets the judge look for that relationship or act between the stated parties. Company relationships with known parties can be checked directly against the graph; geopolitical acts also have completion and location requirements (see [Acts](#acts)).
- **Free text is also allowed.** A model reads the news and decides whether the relationship or act you described happened. The same subject, novelty and horizon requirements apply.

### The distribution

`distribution` says **when** you expect the statement to first appear in the news:

- **Positions 1 to 30** are the days after the round's deadline: position 1 is the first 24 hours after the deadline, position 2 the next 24 hours, and so on.
- **Position 31** is "it does not appear within those 30 days".
- **The numbers are read as shares of their total**, so they do not have to add up to exactly 1: `0.5` on day 1, `0.5` on day 2 and `1` on "not within 30 days" means 25% on day 1, 25% on day 2 and 50% on "not within 30 days". Each number still has to be between 0 and 1. A list of all zeros is not valid.

In the example above the miner forecasts a 30% probability that the deal is reported within 30 days, with more of it on the first days, and 70% that it is not.

![The example distribution: 30% probability of first appearance within 30 days, split across daily bars, and 70% probability of no appearance within 30 days](assets/distribution/forecast-distribution.png)

Read the numbers as **mutually exclusive outcomes**: position 1 means first appearance during the first 24 hours after the deadline; position 2 means first appearance during the next 24 hours; position 31 means no appearance within 30 days. The daily bars above are probabilities out of all possible outcomes, not percentages conditional on the event appearing. Their total is 30%; together with the final 70%, the distribution sums to 100%.

Your distribution is evaluated using the **Continuous Ranked Probability Score (CRPS)** on the daily grid, comparing your cumulative probabilities with the outcome and the house's forecast. See [the scoring guide's CRPS explanation and formula](./scoring-system.md#the-score-of-a-statement), followed by the nonappearance cap, event sharing and worked example that determine your credits.

Put the weight where you really expect it. Weight on the day the statement appears earns the most; weight far from it, or on "not within 30 days" for something that then happens, costs you. Everything on "not within 30 days" can never earn (see [scoring-system.md](./scoring-system.md)).

### Acts

Questions about an **actor** (a state or an armed group, e.g. *Israel*) use the geopolitical relation types [above](#relation-types), with these additional rules:

- **Name the asked actor** as it is known (e.g. *Israel*), as `head` or `tail`.
- **Only an act done after the deadline counts**, not a state that goes on. A threat is not an attack.
- **One act per statement:** no alternatives, lists or hedges.

**`place`** is optional. When given, the act must have landed in that place, however it is spelled; near it does not count.

The exact schema the backend opens forecasts with:

```bash
numi schema
```

## 4. Check it

```bash
numi validate forecast.json        # or pipe the JSON on stdin
```

Prints `{"valid": true, ...}`, or `{"valid": false, "errors": [{"path", "message"}]}` and exits 4.

## 5. Send it

```bash
numi submit --question <question_id> forecast.json
```

`numi submit` checks the forecast against the schema, seals the forecast so it can only be opened after the deadline, signs it with your hotkey, sends it and verifies the receipt the backend signs. The forecast, the sealed bytes and the receipt are saved under `~/.numinous/receipts/<hotkey>/<round>/<question>.json`.

## 6. Follow how it was judged

```bash
numi forecasts                                   # every forecast you sent, oldest first
numi forecasts --round <round_id>
numi forecasts --changed-since 2026-10-20T00:00:00Z
```

Each forecast has a state: `sealed` (before the deadline), `opened` (valid) or `invalid` (with `invalid_reason`). Each statement has a status: `right` (judged correct, with the news event and its date), `wrong` (judged not correct for good, with the judge's reason) or `waiting` (not judged for good yet).

---

# Trading the markets

A **closed question** names one act (who, which relation, to whom and sometimes where) and asks when it is first reported. You do not send a forecast for it: you **trade** it. Each closed question is a **market**, with a public price, and you put alpha behind your view. Up to 50 markets open every Monday at 00:00 UTC, each for at most 30 days.

The price is a distribution of 31 numbers: one for each day since the market opened on which the act can first be reported, and one for "not reported". When you disagree with it, you move it towards your own forecast. The market is an LMSR: a trade wins alpha when it raised the probability of the outcome that happens, and loses alpha when it lowered it (see [how a trade is paid](./scoring-system.md#how-a-trade-is-paid)).

Trading is optional and does not change how your forecasts are scored. The alpha you win is paid by the vault, apart from what your forecasts earn. Miners in profit also share a small part of the emission (see [scoring-system.md](./scoring-system.md)).

## 1. Prepare the alpha that backs your trades

Trades are backed by alpha held in the **vault**, a contract on the chain. Read [vault.md](./vault.md) before depositing: what it can and cannot do with your alpha. It is moved by an EVM key of your wallet, so `numi` never needs your coldkey's password. Once:

```bash
btcli evm key new --wallet my_wallet                              # create the key
btcli evm fund --wallet my_wallet --evm-key default --amount-tao 0.1   # TAO for its fees
btcli evm key show --wallet my_wallet                             # its ss58 mirror
btcli stake transfer --wallet my_wallet --dest <ss58 mirror> \
  --origin-netuid 6 --dest-netuid 6 --amount 20                   # the alpha to deposit
```

The alpha has to be staked on the hotkey you mine with. The password of the EVM key is read from `BT_WALLET_PASSWORD`, or asked for when you run `numi` in a terminal.

```bash
numi vault link                  # once: only this key can deposit and withdraw for your hotkey
numi vault deposit --amount 20
numi vault status                # free and locked alpha; needs no password
```

**Several hotkeys, one coldkey:** one EVM key serves them all. Run `numi vault link` once with each `--hotkey`, and add `--dest-hotkey <the other hotkey>` to `btcli stake transfer` when the alpha is staked on another one. Each hotkey has its own balance in the vault, and one cannot back the trades of another. Run the vault commands of one EVM key one at a time.

`numi` deposits only into the vaults listed in [neurons/miner/vaults.py](../neurons/miner/vaults.py). If it says it does not know the vault, update `numi`; do not send anything to an address that is not on the list.

## 2. Read the markets

```bash
numi markets
```

`price` holds the distribution of 31 numbers and `day` the day the market is on: `"day": 2` is the second number. Days that passed and days the market does not cover cannot be traded.

What has to be reported for each `relation` is in [relations.md](./relations.md).

`status` says where a market stands, and `status_until` when that ends:

| Status | Meaning |
|---|---|
| `opening` | Listed, but not on the vault yet: it cannot be traded |
| `open` | It can be traded |
| `paused` | Trading is stopped for now |
| `ended` | Its time is up and it has no result yet: late news is waited for |
| `resolved` | It has a result, which can still be corrected |
| `finalizing` | The result is final, and the vault is about to pay it |
| `paid` | Finished |
| `voided` | Cancelled: nobody wins or loses |

`disputable` is true until the result is final: until then you can tell us that the act already happened, or that the result is wrong (see [When a market ends](#4-when-a-market-ends)).

Paid and voided markets are printed only when asked for: `numi markets --status paid`.

## 3. Trade

```bash
echo '{"distribution": [0, 0.05, 0.05, ...]}' > numbers.json     # 31 numbers, see below
numi trade --market <market_id> --max-loss 0.5 --dry-run numbers.json
numi trade --market <market_id> --max-loss 0.5 numbers.json
```

- The 31 numbers are one per day since the market opened, and the last for "not reported". They are read as shares of their total. Numbers on days that cannot be traded are ignored.
- The further you move the price, the more you can win and lose. `--max-loss` is the most alpha your position in that market may lose: the price moves towards your numbers only as far as that allows. A trade is not sent without it; with `--dry-run` it can be left out, to see what moving the price all the way would risk.
- `payout_alpha` is what your position pays for each outcome that is still possible, and `max_loss_alpha` the worst of them. It is what you sign, so nobody can take more, and it stays locked until the market ends.
- One trade per market per day (UTC). When the price moved since you read it, the trade is refused and nothing changes: run it again.

```bash
numi positions
numi exit --market <market_id> --dry-run          # what closing it would leave you
numi exit --market <market_id> --max-loss 0.01
```

An exit is the trade of the day in that market. After it your position pays the same whatever happens next, but what it had locked stays locked until the market ends: an exit does not count when the act turns out to have been reported before it.

## 4. When a market ends

1. **Result.** When the act is reported, the market ends with the day of the report. When its last day passes with no report, it waits three more days for late news and ends as "not reported". A trade made after the report does not count.
2. **36 hours to correct it.** `numi markets` shows the result and what you won or lost. If it is wrong, dispute it.
3. **Payment.** At least 12 hours later the vault pays it: what you win and what you had locked go to your free balance.

**The result is wrong.** Say the right one, once per result, while the market is `resolved`. `--result-version` is the `version` shown by `numi markets`:

```bash
numi dispute --market <market_id> --result-version 1 --did-not-happen \
  --reason "the article is about an attack of 2019"
numi dispute --market <market_id> --result-version 1 --happened-on 2027-01-12 \
  --reason "it was reported that day" --link https://...
```

**The act was reported and the market is still running.** Do not wait for its last day: say it at once, without `--result-version`. Sent again for the same day, it replaces the first.

```bash
numi dispute --market <market_id> --happened-on 2027-01-12 \
  --reason "it was reported that day" --link https://...
```

If it is right, the market ends on the day of the report, and the trades made after the report do not count.

Any registered miner can dispute, traded in the market or not. A dispute is read by the team, gets no answer and does not stop the payment by itself. When a result is corrected, `numi markets` shows the new one with its `reason`, and it can be disputed again.

## 5. Withdraw

```bash
numi vault withdraw --amount 10      # asks for it, and says when it is ready
numi vault withdraw                  # once ready: takes it out to your coldkey
```

`state` says what happened: `requested`, `waiting` (nothing was done, see `ready_at`), `withdrawn` or `cancelled` (with `--cancel`). Only the free balance can be asked for, one withdrawal at a time, and one that is not taken out by `expires_at` has to be asked for again. It arrives staked on your hotkey.

When a vault is replaced, markets already open end on the old one. `numi vault status` shows what you still hold there, with the command that takes it out. `numi vault withdraw --sweep` sends to your coldkey the alpha your EVM key holds outside the vaults.

---

# Exit codes

Every command prints JSON. On failure it prints `{"error": ..., "message": ...}` and exits with one of `numi`'s own codes, which start at 3 so they never clash with the two generic ones:

| Code | Meaning | What to do |
|---|---|---|
| 0 | Done | |
| 1 | Unexpected error (a crash, printed as a Python traceback rather than JSON) | Read the traceback; report it if it persists |
| 2 | Wrong usage: a missing, unknown or invalid option | Check `numi <command> --help` |
| 3 | No round is accepting forecasts | Wait for the next round |
| 4 | The forecast is not valid; nothing was sent | Fix it using the errors printed |
| 5 | The backend refused the request | Read the message |
| 6 | The backend could not be reached | Retry later |
| 7 | The hotkey was not found in the wallet folder | Check `--wallet`, `--hotkey` and `--wallet-path` |
| 8 | A forecast for this question was already sent | Nothing to do: sending again before the deadline replaces it |
| 9 | The round's deadline has passed | Wait for the next round |
| 10 | The question is not in the open round | Use a question id from `numi round` |
| 11 | The backend's receipt does not verify | Do not resend; report it |
| 12 | The market is not open for trading | Use a market id from `numi markets` |
| 13 | You have no position in that market | Nothing to exit |
| 14 | The vault is not on the list of this version of `numi`, or there is none yet | Update `numi`; send nothing to that address |
| 15 | The trade can lose more than `--max-loss`; nothing was sent | Raise `--max-loss`, or do not trade |
| 16 | The vault refused the operation | Read the message |
| 17 | The EVM key or the public coldkey could not be used | Check `--evm-key`, `BT_WALLET_PASSWORD` and `--wallet` |
| 18 | The EVM key does not hold that much alpha | Send it more, with the command in the message |
| 19 | A withdrawal is already pending | Take it out or cancel it |
| 20 | There is no withdrawal to take out or cancel | Ask for one with `--amount` |
| 21 | The chain could not be reached | Retry later; check `numi vault status` before sending again |
| 22 | It was sent to the chain, but it is not known whether it went through | Check `numi vault status` before sending again |

---

# Tips

- **Use testnet first:** register on netuid 155 and run every command with `--env test`.
- **Aim at new developments:** deals, investments, supply agreements, launches, capacity expansions, acquisitions, or acts, that are likely to be reported before the question's horizon ends.
- **Beat the house, not the news:** a statement only pays when you call whether and when it appears better than the house does, so the obvious calls (a pair that clashes every day, a subject that announces deals every week) are worth little: the house already expects them.
- **Add a statement only when you believe in it:** a bundle earns its points divided by the square root of its number of statements, and a statement that does not appear costs you for the probability you gave it above the house's, a little more each day (see [scoring-system.md](./scoring-system.md)).
- **Say when:** the same statement with its weight on the right days earns more than with its weight spread over the month.
- **Do not bet on "not within 30 days" in a statement:** a statement that does not appear can never earn, so "this will not appear within 30 days" is not worth sending. If a closed question asks about it, trade it: a market can pay for a right "no".
- **Do not repeat yourself across questions:** the same news only pays you once, in the forecast you sent first.
