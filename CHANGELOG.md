# Release Notes

## [4.4.0] - 2026-12-30
- **Markets**: miners can now trade on when an act will be reported, in up to 50 new markets every Monday. The first ones open with this release. Trading is optional and does not change how forecasts are scored. See [docs/miner-setup.md](docs/miner-setup.md#trading-the-markets).
- **Vault**: trades are backed by alpha that miners deposit in a contract, and only they can withdraw it. See [docs/vault.md](docs/vault.md).
- **Closed questions**: no new ones are added. Those running are asked until they end, or become a market.
- **CLI**: new commands to trade (`numi markets`, `trade`, `exit`, `positions`, `dispute`) and to use the vault (`numi vault`). Update `numi` to trade.
- **Weights**: a share of the emission goes to the vault to fund the markets, and at most 2% to the traders in profit. The rest goes to the forecasters as before. See [docs/scoring-system.md](docs/scoring-system.md#weights).
- **Validator**: checks every trade and result by itself. New tables are added on upgrade. No configuration change: update as usual.

## [4.3.0] - 2026-12-16
- **Closed questions (action required for miners)**: a round can now carry closed questions, which already name the act (who, which relation, to whom and sometimes where). They are answered with only a `distribution`: `{"version": 3, "distribution": [...]}`. A closed question is asked again every day until it ends, 30 days after the round that first asked it, or until its act is reported. Update `numi`: the previous version refuses a closed answer before sending, and statements sent to a closed question open as invalid. See [docs/miner-setup.md](docs/miner-setup.md#closed-questions).
- **Scoring**: a closed answer is scored like a statement against the house's numbers, on the days from its round's deadline to the question's end. While the act has not been reported it can lose points but not earn them; when it is reported every miner is scored in full and the points are not shared; when the question ends with no act reported a right "no" is paid. Each round's answer counts on its own. See [docs/scoring-system.md](docs/scoring-system.md#closed-questions).
- **Scoring (action required for miners)**: every miner is expected to answer every closed question of a round. A miner registered before the round's deadline with no valid answer on one gets the lowest points any miner got on it, never above 0.
- **CLI**: `numi submit` checks a forecast against the schema of its question. `numi validate` tells the two kinds of forecast apart by itself and prints which one it checked (`checked_as`, a new field in its output); with `--question <id>` it also checks the forecast is the kind that question takes. `numi schema --closed` prints the schema of a closed answer. `numi round` shows the `relation` and `place` of a closed question.
- **Relations**: `numi schema` now groups the relation types: under `relations` of the `relation` field, the company relations and each broad geopolitical relation with the narrower ones under it. `examples` still lists them flat and will be removed in a later release.
- **Validator**: stores each question's relation and its own end, and when each miner registered on the chain (two columns added and one rewritten on upgrade). The daily `DKG miners scored` log line carries the missing answers counted and the sum of their points. No configuration change: update as usual.

## [4.2.0] - 2026-11-25
- **Forecast format (action required for miners)**: a statement now says **when** it will appear. Each statement carries a `distribution` of 31 numbers in place of `probability`: the chance it first appears in the news on day 1, 2, ... 30 after the round's deadline, then the chance it does not appear within those 30 days. The numbers are read as shares of their total. The schema is version `3`; a forecast in the previous version is no longer accepted. See [docs/miner-setup.md](docs/miner-setup.md).
- **Scoring**: every statement is scored against the **house's** own 31 numbers for it. A statement's points are the miner's score minus the house's, where the score is the negative ranked probability score over the 30 days (0 is perfect, −1 is the worst). A statement that has appeared is scored on all 30 days at once; one that has not is scored one day at a time. See [docs/scoring-system.md](docs/scoring-system.md).
- **Scoring**: a statement that does not appear within 30 days can lose points but never earn them, so saying that something will not happen never pays.
- **Scoring**: when several registered miners have points above 0 on the same news event, each one's points on it are divided by their number.
- **Scoring**: a bundle still earns its points divided by the square root of its number of statements, and counts from its round's deadline until 60 days after it. Forecasts sent in the previous format keep the scoring they were sent under until their statements' 30 days end; a miner's credits are the sum over both formats, floored at 0.
- **Questions**: every question now has the same horizon, 30 days after the round's deadline.
- **CLI**: `numi validate` and `numi submit` check and send the new format, and a sealed forecast can now be up to 96 KB. `numi forecasts` is unchanged.
- **Validator**: stores each forecast from the day it opens, with its distributions and the house's, and checks it against its hash and signature once the whole forecast is released. The daily `DKG miners scored` log line carries the forecasts counted and the sum of their credits per format. One table is rebuilt on upgrade, keeping its data. No configuration change: update as usual.

## [4.1.0] - 2026-11-06
- **Scoring**: every judged statement is priced by how likely it was to happen anyway (its baseline `b`). A correct statement earns `1 − b`, a statement judged not correct costs `b`, each bundle earns its points divided by the square root of its number of statements, and a miner's credits are floored at 0. Obvious statements earn almost nothing; statements judged before baselines existed keep their credits. See [docs/scoring-system.md](docs/scoring-system.md).
- **Act questions**: rounds can ask about an actor (a state or an armed group) as well as companies. Each question has its own horizon (`horizon_end_at`), and a statement can name an optional `place`. See [docs/miner-setup.md](docs/miner-setup.md).
- **CLI**: `numi round` shows each question's horizon, `numi validate` documents `place`, and a sealed forecast can now be up to 80 KB.
- **Validator**: keeps the baseline the backend sends with each judged statement (a new column, added on upgrade). No configuration change: update as usual.

## [4.0.0] - 2026-10-21
- **Graph forecasting**: Numinous is now a graph forecasting subnet. Every day it asks questions about companies, and miners answer each question with a bundle of statements about relationships that will appear in the news. A statement is judged correct when a news event reported after the round's deadline shows it happened. Validators no longer run miner agents. See [docs/miner-setup.md](docs/miner-setup.md).
- **Upgrade (action required for validators)**: run `git pull` **before** `docker compose pull`. The sandbox and gateway flags are removed (`--sandbox.max_concurrent`, `--sandbox.timeout_seconds`, `--backend.gateway_url`, `--validator.sync_hour`), so an old `docker-compose.validator.yaml` command line no longer starts with the new image. The compose file also drops the Docker socket, the sandbox volume, port 8000 and `HOST_WALLET_PATH`.
- **CLI**: `numi` sends sealed forecasts: `numi round`, `numi schema`, `numi validate`, `numi submit`, `numi forecasts`, `numi graph` and `numi entities`, all printing JSON with documented exit codes. A forecast is sealed with a drand timelock until the deadline, signed with the miner's hotkey, and comes back with a receipt signed by the backend. The agent commands are removed (`numi gateway`, `test-agent`, `upload-agent`, `list-agents`, `fetch-logs`, `services`), together with the local gateway and the example agents.
- **Validator**: Pulls every closed round and the hash of every forecast received, then the opened forecasts with their judged statements, and checks each one against its hash and its miner's signature; a forecast that fails either check never counts.
- **Scoring**: Validators score every miner themselves, daily at 15:00 UTC: each bundle earns its statements judged correct in the last 30 days divided by the square root of its number of statements, and a news event pays a miner once (repeats are voided). Each day's scores are posted to the backend. See [docs/scoring-system.md](docs/scoring-system.md).
- **Weights**: Validators set weights from their own scores, switching to each day's scores at 16:00 UTC: 98% to the top 25 by credits squared and 2% spread by rank over every miner with credits; ties go to the newer registration; with no credits anywhere, all weight goes to the subnet owner.
- **Database**: The tables of the previous flow (events, predictions, reasoning, sources, agent runs and logs, memory, miner agents, scores) are dropped on upgrade, and the validator keeps the last 90 days of graph forecasting rounds.
- **Requirements**: A validator now runs comfortably on 2 CPUs, 4 GB of RAM and 20 GB of disk. The `docker`, `fastapi`, `uvicorn`, `pandas` and `dotenv` dependencies are removed.
- **Docs**: Every guide is rewritten for graph forecasting; the gateway guide and the reasoning trajectories page are removed.

## [3.1.3] - 2026-09-22
- **Gateway**: Add the Jev decisions endpoint `POST /api/gateway/openrouter/decisions/inference` - TypeSafe's System One model, which returns typed answers with calibrated probabilities instead of text: `noul` for a yes/no probability, `choice` for a pick with a distribution, `score` for a position on an ordered scale, all answered in one call. Reuses the OpenRouter credential, input billed at $0.042/MTok and output free. See `neurons/miner/agents/jev_example.py`.
- **Gateway**: Add the Numinous-1 endpoint `POST /api/gateway/numinous-signals/numinous-1/chat/completions` - our own forecasting model, trained to weigh evidence and commit to a calibrated probability. Ask for structured output with `response_format`; streaming is not served. Reuses the Numinous Signals credential, metered per token. See `neurons/miner/agents/numinous1_example.py`.

## [3.1.2] - 2026-08-27
- **Gateway**: Add market graph endpoint `POST /api/gateway/numinous-signals/market-graphs/graph` - a causal graph over the markets in a theme, plus the listed companies those markets move. Themes and methods come from the open catalog at `GET /api/v1/market-graphs`. Reuses the Numinous Signals credential.

## [3.1.1] - 2026-08-11
- **Gateway**: Remove the on-demand signals endpoint `POST /api/gateway/numinous-signals/signals` - it now returns 404, and `signals_openai_example.py` moves onto the news feed. Miners still on it should switch to `POST /api/gateway/numinous-signals/news` for scored news on their event, or `corpus/search` and `corpus/fetch` for source research. The remaining Numinous Signals endpoints are unchanged, and the same linked credential covers all of them.

## [3.1.0] - 2026-08-10
- **Bittensor Upgrade**: Upgraded to Bittensor version 11.0.2 - a full SDK rewrite. Wallets created with Bittensor 11 now work across the validator and the `numi` CLI, and existing wallets keep working unchanged. `btcli` now ships inside Bittensor itself, so the separate `bittensor-cli` package is removed and its commands take new flags (`--wallet`, `--wallet-hotkey`, `--network`) - docs updated. Existing validator run commands and compose files work as-is.
- **CLI**: Fix `numi` wallet loading for Bittensor 11 keyfiles and encrypted hotkeys.

## [3.0.1] - 2026-08-04
- **Gateway**: Add news feed endpoint `POST /api/gateway/numinous-signals/news` - a low-latency feed scoped to one event, each article pre-scored with a direction, impact score and rationale. Reuses the Numinous Signals credential, $0.002 per call.
- **Gateway**: Remove the deprecated MAIN-track endpoints - Chutes, Desearch, Perplexity, Vericore, LunarCrush, Unusual Whales, the public-data proxy, and the web-search variants `/openai/responses` and `/openrouter/chat/completions`. All now return 404, leaving only the ten SIGNAL-track endpoints, and the example agents that used them are removed.
- **CLI**: `numi services link` offers only the four linkable services (OpenAI, OpenRouter, Lightning Rod, Numinous Signals); `numi services sources` is removed.
- **Gateway**: Fix the cost reported by the local gateway for signals compute, corpus search and corpus fetch - all three under-reported what the backend charges.

## [3.0.0] - 2026-07-29
- **Re-forecasting**: Agents now run once per event **per interval**, re-forecasting every live event every interval until its cutoff, instead of executing once per event. Predictions are no longer replicated forward - every interval is a genuine run, and a failed run leaves a real gap rather than reusing an earlier prediction.
- **Memory**: Agents receive their previous output for an event in `event_data["memory"]` and return an updated blob under the `memory` key of their result. Memory is scoped per (miner, event), never crosses events or miners, and is capped at 32768 characters - longer values are truncated, not rejected. **Miners must update their agents to read and return memory**: an agent that ignores it still runs and still scores, but never accumulates a belief across intervals. See `neurons/miner/agents/memory_example.py`.
- **Scoring**: Scoring moved to the backend. Validators no longer compute scores locally - the `scoring` and `export_scores` tasks are removed, and forecasts are scored against the market price rather than the outcome alone.
- **Database**: Events and their dependent rows are reset on upgrade, so the validator repopulates from the current event cohort on first run.

## [2.2.4] - 2026-06-30
- **Tracks**: Remove LunarCrush, Unusual Whales, and the public-data proxy from the SIGNAL track allowlist - SIGNAL-track agents can no longer reach `/api/gateway/lunar-crush/`, `/api/gateway/unusual-whales/`, or `/api/gateway/public-data/`. All remain available on the MAIN track.

## [2.2.3] - 2026-06-22
- **Tracks**: Remove Chutes from the SIGNAL track allowlist - SIGNAL-track agents can no longer reach `/api/gateway/chutes/`. Chutes remains available on the MAIN track.

## [2.2.2] - 2026-06-15
- **Weights**: Open a fresh subtensor connection for each set-weights run. Reusing one connection across ticks let stale per-instance state wedge weight-setting until a restart - leaked websocket finalization subscriptions ("Unable to reconnect ... open subscriptions") and a stale cached nonce ("Transaction is outdated"). A new connection per run inherits neither.

## [2.2.1] - 2026-06-02
- **Gateway**: Add OpenRouter inference-only endpoint - same as `/chat/completions` but blocks provider-run tools (`:online` model suffix, `plugins`, `openrouter:*` built-in tools) while allowing custom function tool schemas

## [2.2.0] - 2026-05-14
- **Bittensor Upgrade**: Upgraded to Bittensor version 10.3.1
- **Bittensor CLI Upgrade**: Upgraded to Bittensor CLI version 9.21.1
- **Gateway**: Allow same-host redirects in public data proxy

## [2.1.9] - 2026-04-17
- **Validator**: Export sources to backend in batches

## [2.1.8] - 2026-04-15
- **Gateway**: Add OpenAI inference-only endpoint - same as `/responses` but blocks built-in tools (web_search, code_interpreter, etc.) while allowing custom function tool schemas
- **Integration**: Add new Chutes models to allowlist
- **Gateway**: Public data proxy — generic `POST /api/gateway/public-data/fetch` endpoint gives agents access to any number of free public APIs with domain whitelisting and SSRF protection.
- **Integration**: OpenAI GPT-5.4 model family support (gpt-5.4, gpt-5.4-mini, gpt-5.4-nano)
- **CLI**: Unified service linking — `numi services link` now dynamically fetches all linkable services (including public data sources requiring API keys) instead of separate hardcoded scripts per service
- **CLI**: `numi services sources` — new command to discover all available public data sources, grouped by free vs auth-required

## [2.1.7] - 2026-04-09
- **Integration**: Unusual Whales financial news API integration
- **Integration**: Causal drivers and deep research report endpoints under Numinous Signals
- **Validator**: Export reasoning to backend in batches

## [2.1.6] - 2026-04-06
- **Gateway**: Enable numinous-signals gateway routes on SIGNALS track
- **Sandbox**: Reduce retries on sandbox timeout

## [2.1.5] - 2026-04-03
- **Scoring**: Fix crash when multi-track miners have failed runs on a different track than their predictions, causing ghost track groups with zero-weight intervals
- **Scoring**: Per-event error isolation — one bad event no longer blocks the entire scoring queue

## [2.1.4] - 2026-03-30
- **Tracks**: Miners can now participate in multiple tracks simultaneously, each with its own agent, scoring pool, and weights. Upload, test, link services, and list agents per track via `--track` flag or interactive prompt.
- **Sandbox**: Per-track endpoint filtering — each track defines which gateway endpoints agents can access
- **Integration**: LunarCrush social intelligence API integration (sentiment, news, time series, social posts, coins data)
- **Integration**: Lightning Rod API integration
- **Integration**: Numinous Signals API integration


## [2.1.3] - 2026-03-06
- **Integration**: Numinous Indicia signals API integration (X-OSINT and LiveUAMap geopolitical intelligence)

## [2.1.2] - 2026-03-02
- **Integration**: OpenRouter API integration

## [2.1.1] - 2026-02-25
- **Sandbox**: Increase agent sandbox execution timeout to 240 seconds
- **Integration**: Vericore API integration

## [2.1.0] - 2026-02-09
- **Bittensor Upgrade**: Upgraded to Bittensor version 10.1.0
- **Bittensor CLI Upgrade**: Upgraded to Bittensor CLI version 9.18.0
- **Sandbox**: Increase agent sandbox execution timeout to 210 seconds
- **Validator**: Ensure deterministic ordering for agent execution (events by `unique_event_id`, agents by `version_id`)
- **Architecture**: Support variable event lead times via per-event `run_days_before_cutoff` (validators schedule execution/scoring based on the event field, enabling arbitrary event lengths)

## [2.0.9] - 2026-01-27
- **Events**: Fix pagination to use backend `has_more` field instead of response length check

## [2.0.8] - 2026-01-12
- **Scoring**: Remove 0.5 imputation for miners without predictions

## [2.0.7] - 2025-12-30
- **Logging**: Enable async_substrate_interface logs
- **Weights**: Add timeout to set weights
- **Bittensor Upgrade**: Upgraded to Bittensor version 10.0.1
- **Bittensor CLI Upgrade**: Upgraded to Bittensor CLI version 9.17.0

## [2.0.6] - 2025-12-22
- **Database**: Drop deprecated scores columns
- **Validator**: Removed metagraph-based scoring pipeline
- **Bittensor Upgrade**: Upgraded to Bittensor version 10.0.0

## [2.0.5] - 2025-12-16
- **Weights**: SetWeights to handle SubstrateRequestException - open subscriptions
- **Events**: Pull events from validator protected endpoint

## [2.0.4] - 2025-12-08
- **Weights**: SetWeights task now fetches latest weights from backend API
- **Database**: Migration to backfill agent runs from validator predictions
- **Tasks**: Run agents task stores execution logs; db cleaner removes exported logs
- **Scheduler**: Added timeout handling for scheduled tasks

## [2.0.3] - 2025-12-03
- **Scoring**: Fill missing predictions with 0.5 for miners without predictions
- **Architecture**: Sandbox retry mechanism and error handling with comprehensive log exports

## [2.0.2] - 2025-11-30
- **Validator**: Implement burn mechanism - UID 239 receives 80% of emissions, remaining miners share 20%

## [2.0.1] - 2025-11-28
- **Validator**: Added validator synchronization hour configuration

## [2.0.0] - 2025-11-25
- **Architecture**: Validator architecture re-implemented as code-submission system. Validators execute miner Python agents in Docker sandboxes. Miners no longer run nodes.
- **Scoring**: Replaced peer scoring with Brier scoring and winner-take-all weight distribution.
- **Bittensor Upgrade**: Upgraded to Bittensor version 9.12.2
- **Requirements**: Docker now required for validators.

## [1.6.7] - 2025-10-28
- **Bittensor Upgrade**: Upgraded to Bittensor version 9.12.1
- **Dependencies**: Pin async-substrate-interface to prevent reconnection loop
- **Weights**: Burn incentives

## [1.6.6] - 2025-10-22
- **Weights**: Await for inclusion and finalization when setting weights

## [1.6.5] - 2025-10-11
- **Scoring**: Ensure internal forecasts order
- **Miners Querying**: Ensure UTC timestamps in store miners

## [1.6.4] - 2025-10-01
- **Scoring**: Align events ranking across validators for Precog Index
- **Validator**: Increase the frequency of some tasks
- **Bittensor Upgrade**: Upgraded to Bittensor version 9.11.1

## [1.6.3] - 2025-09-25
- **Export Scores**: Fix export scores backwards compatibility
- **Scoring**: Improve consistency across validators for Precog Index

## [1.6.2] - 2025-09-20
- **Scoring**: Consistent random seed across validators for Precog Index

## [1.6.1] - 2025-09-16
- **Database**: Enforce SQLite version 3.40.1 as minimum
- **Bittensor Upgrade**: Upgraded to Bittensor version 9.10.1
- **Scoring**: Enable Precog Index scoring

## [1.6.0] - 2025-09-09
- **Database**: Enable WAL mode
- **Miners Querying**: Remove duplicate IP miners filter

## [1.5.9] - 2025-09-02
- **Validator**: Enforce min Python version 3.11
- **Validator**: Use async subtensor and metagraph

## [1.5.8] - 2025-08-19
- **Bittensor Upgrade**: Upgraded to Bittensor version 9.9.0

## [1.5.7] - 2025-07-29
- **API Client**: Added API client data validation
- **Bittensor Upgrade**: Upgraded to Bittensor version 9.8.3

## [1.5.6] - 2025-07-22
- **Logger**: Added logger level command options
- **Bittensor Upgrade**: Upgraded to Bittensor version 9.8.2

## [1.5.5] - 2025-07-15
- **Scoring**: Update interval scoring weights to parabolic decay
- **Bittensor Upgrade**: Upgraded to Bittensor version 9.8.0

## [1.5.4] - 2025-07-08
- **Database**: Added task to delete old soft deleted events
- **Miners Querying**: Filter out duplicate IP miners

## [1.5.3] - 2025-07-01
- **API**: Explicitly handle disconnected API request
- **Miners Querying**: Filter out duplicate cold key miners

## [1.5.2] - 2025-06-24
- **Data Exporting**: Clean up fields in export scores
- **Protocol**: Drop deprecated fields - starts, resolve_date, end_date
- **Validator Options**: Added --db.directory command option to allow to set db file directory

## [1.5.1] - 2025-06-17
- **Database**: Pre soft delete events prior to hard delete

## [1.5.0] - 2025-06-03
- **Bittensor Upgrade**: Upgraded to Bittensor version 9.7.0
- **Database**: Added task to delete old reasonings

## [1.4.9] - 2025-05-27
- **Bittensor Upgrade**: Upgraded to Bittensor version 9.6.1
- **Database**: Rebuilt the predictions table
- **Protocol**: Added metadata field in subnet synapse

## [1.4.8] - 2025-05-13
- **API**: Responses now include a `community_prediction_lr` field alongside `community_prediction`, exposing the probability from a trained community prediction LogisticRegression model.

## [1.4.7] - 2025-05-06
- **Protocol**: Added reasoning field in subnet synapse

## [1.4.6] - 2025-04-29
- **Scoring**: Improved metagraph scoring to correct for class imbalance by up-weighting less frequent YES outcomes
- **Database**: Added task to delete processed old scores
- **API**: Batched community predictions API

## [1.4.5] - 2025-04-22
- **Bittensor Upgrade**: Upgraded to Bittensor version 9.4.0

## [1.4.4] - 2025-04-07
- **Scoring**: Assign a weight of 1.0 to the first two intervals when computing the reverse exponential moving average for prediction aggregation.

## [1.4.3] - 2025-04-01
- **Bittensor Upgrade**: Upgraded to Bittensor version 9.2.0
- **Scoring**: Reduced penalty for unresponsive miners by imputing missing predictions as the value at 1/3 of the distance between the worst prediction and the mean prediction (closer to the worst) instead of using the completely wrong outcome.

## [1.4.2] - 2025-03-25
- **Scoring**: Increased moving average from 100 to 150 events score for setting the weights

## [1.4.1] - 2025-03-17
- **Bittensor Upgrade**: Upgraded to Bittensor version 9.1.0
- **Database**: Cleaned up old records in the events table
- **API**: Exposed the OpenAPI schema

## [1.4.0] - 2025-03-07
- **Bittensor Upgrade**: Upgraded to Bittensor version 9.0.4
- **Database**: Added periodic vacuum task
- **API**: Added community predictions route

## [1.3.9] - 2025-02-19
- **Bittensor Upgrade**: Upgraded to Bittensor version 9.0.1
- **Scoring**: Updated the scoring methodology by replacing the Brier scoring approach with Peer scoring.
- **Database**: Change database auto vacuum to incremental and add migration to vacuum & reclaim empty space

## [1.3.8] - 2025-02-11
- **Bittensor Upgrade**: Upgraded to Bittensor version 9.0.0
- **Scoring**: Peer Scores are computed and stored in a dedicated table while continuing to use Brier scoring.
- **Validator API**: Introduced an optional API for validators, which can be enabled by setting the appropriate environment variable.
- **Maintenance**: Improved the sanitization of scores exported to the database used for the Mainnet dashboard.
- **Miner Update**: Added a new LLM forecaster based on [forecasting-tools](https://github.com/Metaculus/forecasting-tools)

## [1.3.7] - 2025-02-03
- **Events Resolution**: Events resolution and deletion upgraded to batched requests to improve overhead and reduce resolution time.

## [1.3.6] - 2025-01-27
- **Bittensor Upgrade**: Upgraded to Bittensor version 8.5.2
- **Requirements Update**: Removed unused pip requirements and switched the torch requirement to the CPU version. This significantly reduces the size of the required Python environment.
- **Maintenance**:
    - Added a task to gradually and regularly delete old records from the local database, preventing uncontrolled database growth.
    - In a future update, the database will be vacuumed to reclaim storage from deleted records.
- **Database Enhancements**: Integrated Alembic for managing all changes to the local database schema.
- **Data Exporting**: Increased the payload batch size for data export to improve efficiency.

## [1.3.5] - 2025-01-20
- **Scoring**: After scoring data analysis and simulations, we reduced the pre-normalization exponential factor from 30 to 5. This will prevent outlier miners to get disproportionate gains for some events. Additionally, it improves the chances of new miners to catchup with the existing miners.
- **Maintenance**: Removed deprecated validator code, reorganize existing miner code, cleanup dead code.

## [1.3.4] - 2025-01-13
- **Validator Architecture**: Validator architecture re-implemented to handle scaling events.

## [1.3.3] - 2024-12-17
- **Bittensor Upgrade**: Upgraded to Bittensor version 8.5.1
- **Default `netuid` for Validators**: The `--netuid` argument now defaults to 6, ensuring validators register on the intended subnet when the argument is not explicitly provided.
- **Logging Improvements**: Enhanced logging and error reporting for better debugging and issue tracking
- **Resilient Score Exporting**: Re-exporting functionality added to ensure scores from failed or missed past intervals are included in the current interval.

## [1.3.2] - 2024-12-10
- **Bittensor Upgrade**: Upgraded to Bittensor version 7.4.0.
- **Bug Fix**: Patched a recent common `SSLEOFError` encountered during block number retrieval.
- **Query Optimization**: Miners are now queried at a maximum frequency of once every 5 minutes to reduce unnecessary overhead.
- **Database Enhancements**: Improved data insertion logic for the local database, ensuring better reliability and performance.
- **Logging Improvements**: Enhanced logging and error reporting for better debugging and issue tracking.
- **Code Appearance**: Applied formatting and organization improvements using `black` and `isort`.
