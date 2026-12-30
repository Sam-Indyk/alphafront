# AlphaFront — a superhuman OpenFront agent for free-for-all

Written 13 Nov 2026 from `openfrontio/OpenFrontIO` at commit `2f8df64` (pinned as
the `openfront/` submodule) and from `polytopia-zero` (`CLAUDE.md`, `PLAN.md`,
`docs/TRAINING_LOG.md`).

Every number is tagged with where it came from: **[src]** read in the OpenFront
source, **[api]** returned by OpenFront's public API on 13 Nov 2026,
**[measured]** run on this laptop, **[theirs]** stated in OpenFront's docs,
**[guess]** planning arithmetic nothing has measured yet.

## Goal, and what "best in the world" will mean

**Target: free-for-all (FFA)**, with the whole action set a human has, including
alliance requests, acceptance, rejection, extension, betrayal, embargoes,
targeting, emojis and quick chat.

FFA is played in two forms, and the agent should lead both:

| | Public FFA | Ranked FFA |
|---|---|---|
| Humans per game | 10–80 seen in a sample; up to 125 on crowded maps [api, src] | 4–5 [api] |
| Other players | The map's nations at Medium, plus 400 tribes (100 on compact maps) [src] | 400 tribes, no nations [api] |
| Ends when | One player holds over 80% of the land. After 30 min the bar drops 2 points a minute. [src] | Last human standing, 80% of the land, or a 20 min timer (largest territory wins) [src, api] |
| Volume | About 6,400 games a day [api] | Sporadic: 0, 47, 83 and 738 games in four two-day windows [api] |
| Rated | No | Yes. The top entry is Elo 2,615 with 800 wins in 1,108 games. [api] |

**Done means** the agent holds the top ranked-FFA rating, and wins public lobbies
at a higher rate than any human does, under a human client's input limits (the
server allows 10 intents a second and 150 a minute [src]).

**Both need permission.** OpenFront's terms forbid "any automated means or
interface not provided by us" [src: `resources/public/terms-of-service.html`].
Training locally on the open-source engine and reading games through the
documented public API are fine. Until OpenFront agrees to a labelled bot
account, strength is measured offline and on a self-hosted server.

## What FFA is, as the source defines it

- **Engine.** Deterministic TypeScript, about 40k lines, headless in Node. Ten
  ticks a second. Perfect information: every client receives every player's
  troops, gold, attacks and alliances. [src]
- **Economy.** Troops grow by `(10 + troops^0.73 / 4) × (1 − troops/max)` per
  tick, so growth peaks at an interior troop level. [src]
- **Combat.** An attack is `(target player, troop count)`; the engine spreads it
  along the shared border. Spawn, boats, building, warships and nukes take a
  tile. [src]
- **Alliances.** A request expires after 20 s. There is no accept intent:
  sending a request back accepts it. An alliance lasts 5 minutes and extends if
  both sides ask. Breaking one makes the breaker a traitor for 30 s (defence
  halved, attack speed cut) and lowers every neighbouring nation's opinion of
  them. Allies cannot attack each other. [src]
- **Donations** are off in public and ranked FFA. [src]
- **What humans actually do.** One 53-human public game (18.5 min): 2,791
  attacks, 668 builds, 606 boats, 243 alliance requests, 73 extensions, 58
  upgrades, 24 emojis, 21 rejections, 18 retreats, 10 betrayals, 7 embargoes,
  6 targets, 5 warship moves, 3 quick chats. Alliance requests are the fourth
  most common action. Players sent 162 spawn intents between them, so most
  re-pick their spawn. [api]
- **Human games are available.** Each record holds every intent of every turn,
  a state hash every 10 turns and the build commit. The 53-human record is 90 KB
  compressed. [api]

## What was measured

| Workload | Result |
|---|---|
| World map, 70 nations, 400 tribes, 12,000 ticks (a 20-minute game), one core, profilers off | 28.3 s: **424 ticks/s**, 2.36 ms mean tick, 156 MB peak heap [measured] |
| Same, first 3,000 ticks, execution profiler on | 336 ticks/s. Attacks 37% of engine time, per-player upkeep 25%, nation AI 23%. [measured] |
| Ranked shape through `env/`: Africa, 5 scripted seats, 400 tribes, to the 20-minute timer | 44 s: 271 ticks/s, about 450 MB per process [measured] |
| Public shape through `env/`: World, 50 scripted seats, nations and tribes, to the end | 64 s for 32,709 ticks (the weak scripts took 54 game-minutes): 513 ticks/s, 620 MB [measured] |
| Ranked shape, 22 games at once (one per logical core) | 1,533 ticks/s in total, 7.1 times one game alone, 8.8 GB [measured] |

Scaling across cores, same workload, first 3,000 ticks each:

| Games at once | 1 | 4 | 8 | 12 | 16 | 22 |
|---|---|---|---|---|---|---|
| Ticks/s in total | 217 | 707 | 1,038 | 1,288 | 1,367 | 1,533 |

So this laptop plays about one ranked-shape game every 8 seconds, roughly
11,000 a day, before any network runs. The 22 logical cores give 7 times one
core, not 22: six of them are fast, and the engine touches a lot of memory.
The cost of learned seats is not measured yet.

## Why this is easier than Polytopia, and where FFA is harder

Easier: the rules are the real rules, so there is no engine to rebuild or check
against a wiki; there is no fog; human games are free; and a saved game opens in
OpenFront's own replay viewer.

Harder, and all four come from choosing FFA:

1. **It is not zero-sum between two players.** Self-play has no guarantee of
   converging on anything good, and agents trained only against themselves
   settle on alliance habits humans do not share. The agent has to be good
   against how people behave.
2. **Winning is rare.** In a 50-player lobby an average player wins 2% of
   games, so a win-only reward is almost always zero.
3. **Up to 550 players on the board.** The network needs to take in every
   player and their relations with each other, and act for many seats per game.
4. **The game is patched constantly**, as before.

## Design decisions

**1. Wrap the real engine; do not port it.** The environment is a TypeScript
package (`env/`) beside the pinned submodule. It imports `@openfront/engine` and
edits no OpenFront file, so taking an upstream release is a submodule bump.

**2. Encode the world once per game step, then act for each seat cheaply.**
Because information is perfect, every seat in a game sees the same world. One
shared pass encodes the map and all players; each seat then gets a small head
that takes its own player embedding as the query. This is what makes FFA
affordable: at 424 ticks/s a core produces 42 game-seconds per second, which
with 50 learned seats is about 2,100 decisions per core-second [guess from the
measured figure]. A full network pass per seat would starve on any GPU; one
pass per game step would not.

**3. Players are tokens; the map tells the network what each one holds.**
- *Player table*: one row per player (human, nation or tribe) with troops, cap,
  gold, tiles, type, traitor state, building counts.
- *Relations*: alliances with time left, pending requests, attacks with troop
  counts, shared border length, embargoes, targets, recent emojis and chats.
- *Map*, at about 125 × 94 cells: terrain, plus the top few owners of each cell
  and their shares. Each cell's features are built from its owners' embeddings,
  so the map encoder is the same whichever seat is asking.
- Each player's embedding is completed by pooling map features over the cells
  it owns.
- *Scalars*: time, the current win bar, building prices.

**4. Every player intent is an action.** A type, then a pointer, then an
amount. Types: spawn, attack, retreat, boat, cancel boat, build (including
warships and nukes), upgrade, delete, move warship, alliance request (which is
also how to accept), reject, extend, break, target, embargo and embargo-all,
emoji, quick chat, and donations where a lobby allows them. Pointers are a
player (picked from the player tokens), a map cell, or one of the seat's own
units. Legality masks come from the engine's own validators (`canAttack`,
`canSendAllianceRequest`, `buildableUnits`, `canTarget`, `canSendEmoji`), the
ones the client's menu uses. Host and server intents (kick, pause, config) are
excluded.

**5. One decision per second per seat.** Humans in the sample averaged far
fewer actions than that. Revisit once the human data shows the real gap
distribution. Apply each intent after a random 1–3 tick delay in training.

**6. Learn from humans first.** Behaviour cloning on public and ranked FFA
records, conditioned on how well that player did. The clone is then three
things: the starting policy, the population the agent trains against, and the
yardstick it is measured against.

**7. Train against a lobby that looks like the real one.** Each training game
seats a few copies of the learner among cloned humans, past snapshots, the
built-in nations and tribes. Pure self-play is a minority of games. The learner
is also held near the clone on diplomatic actions by a KL penalty, so that it
keeps making and answering alliance requests the way people expect. This is
the main defence against harder point 1.

**8. Reward: winning, plus placement while winning is rare.** The terminal
reward mixes a win with a rank score (the share of opponents out-lasted or
out-held, polytopia-zero's `2 × pairwise − 1`), shifting toward win-only as
training goes on. Auxiliary value heads predict final land share, placement
and survival time so the critic has dense targets.

**9. PPO in a league; search later if at all.** Forking costs about 100 ms
[theirs] and the game is simultaneous, so tree search is not the main method.
A shallow lookahead at evaluation time is an optional late step.

**10. Actors in Node, learner in Python.** Node workers step games and encode
compact observations; one Python process batches GPU inference and trains.
polytopia-zero measured why (a policy copy per worker gave 660 steps/s against
2,660 for one GPU process). `polytrain/`'s PPO, league, PFSP and checkpoint
code carries over; the environment, encoder and heads are new.

## What carries over from polytopia-zero

| Lesson there | Applied here |
|---|---|
| Widening the training distribution all at once erased run 4's skill (19.8/32 → 10.2/32) | Lobby size, map and map size are separate axes. One moves per stage, and earlier stages keep at least 20% of games. |
| Elo deflated with seat count (−236 at 16 seats) until results were scored pairwise | Use `pairwise_score` for ratings and the rank reward from the start. |
| Every non-learner seat was a copy of one opponent | Each seat draws its own opponent, grouped so each distinct network runs one batched pass. |
| Training used one core of sixteen for seven runs | The actor/inference split is built before any long run. |
| Scaling parameters without scaling samples learns worse | Net size follows measured samples per hour. |
| The type head collapsed while summed entropy looked healthy | Keep the per-head and per-action floors; log the action mix against the human mix, diplomacy included. |
| A permanent exploration bonus paid +0.58 per episode against ±1 | Exploration and shaping terms anneal to exactly zero unless potential-based. |
| Eval lines were compared across different eval sets | One fixed eval suite and a head-to-head script from day one. |
| Buckets of 4–6 games were read as signal | No number is reported under 200 games. In FFA, win rates are small, so most comparisons need more. |
| `best.pt` was selected on a training opponent | Promotion uses held-out lobbies. |
| The replay header lost a field and the determinism gate failed silently | Records carry seed, full config and engine commit; a round-trip test covers each configuration. |
| Masks and the engine's accepted set drifted | A test checks that every unmasked action is accepted and that accepted actions are never masked. |
| Win rate against own snapshots was the best progress signal | Logged every iteration with value loss and explained variance. |
| Checkpoints were clobbered and nights were lost | Atomic saves, auto-resume, explicit output directories. |

## Evaluation

- **The question asked:** put one agent in a standard lobby and count how often
  it wins and where it places, against the same lobby with a clone in that
  seat. The pairing uses the same seed, so luck in the spawn cancels.
- **Standard lobbies:** ranked-FFA shape (5 seats, tribes only) and public
  shape (25 and 50 seats, nations and tribes), filled with clones of mixed
  ability, then with past snapshots mixed in.
- **Baselines:** no-op, random legal, the built-in nation AI at Hard and
  Impossible, a tuned script, clones by ability.
- **Behaviour dashboards:** action mix against humans; alliances offered,
  accepted, extended and broken; how often the agent is betrayed; troop level
  against the growth optimum.
- **Humans:** a self-hosted server with invited players in the normal client;
  then, with OpenFront's agreement, a labelled account.

## Milestones

Durations are rough guesses for one person.

| # | Deliverable | Gate | Est. |
|---|---|---|---|
| M0 | Environment package: reset, step, snapshot, record export. Determinism and snapshot tests. Throughput on ranked and public shapes, one core and all cores. | Numbers recorded here. *Watch: a scripted lobby in the real replay viewer.* | 1 wk |
| M1 | Observation encoder, action codec for every intent, masks, baselines, eval suite and head-to-head script. | Mask test passes; tuned script beats Nation Impossible in a 5-seat lobby. | 3 wk |
| M2 | Record downloader with daily deletion sync, commit-matched re-simulation checked against recorded hashes, dataset, behaviour cloning. | Clone's action mix matches humans, alliances included; clone beats Nation Hard. | 4 wk |
| M3 | Actor/inference split with the shared encoder; PPO on ranked-FFA shape, one map. | Learner wins well above 1 in 5 against four clones, and beats its own snapshots while climbing. | 5 wk |
| M4 | League; widen one axis per stage: maps, then lobby size 12 → 25 → 50 → 80, then compact. | No collapse at a boundary; win rate in a 50-seat clone lobby several times the 2% base rate. | 8 wk |
| M5 | Optional lookahead; special modifiers (random spawn, starting gold, doomsday clock). | Measured gain at equal time per move. | 3 wk |
| M6 | Self-hosted human lobbies, then a sanctioned ranked-FFA run. | The goal above. | open |

## Risks

1. **Clones are not people.** The learner may win by exploiting quirks of the
   cloned humans that real players do not have. Mixed-ability clones, the KL
   penalty and self-hosted human lobbies are the checks; this is the largest
   risk in the plan.
2. **Inference cost.** The shared encoder is a design assumption until it is
   built and timed with 50 seats.
3. **Re-simulating human games** needs one checkout per deployed commit. Start
   with recent builds and drop any game whose hashes do not match.
4. **Balance patches.** Pin a commit per training generation and fine-tune on
   each release.
5. **Compute.** 16 cores, 32 GB and a 6 GB GPU. Enough for the clone and the
   small-lobby stage [guess]; the large-lobby stages probably need more cores.
6. **Player data.** The API asks consumers to poll
   `/public/players/recently-deleted` daily and delete those players' data.
   Store public IDs, not names.

## Status

- **M0 is done except for one item.** `env/` has reset, step, spawn, snapshot
  and record export, a scripted seat that uses the diplomacy intents, and seven
  passing tests: determinism, replay from a record, snapshot resume, and
  bit-for-bit agreement with OpenFront's own harness. The throughput numbers
  are above.
- **Not done:** nobody has yet opened an exported record in OpenFront's replay
  viewer. The record parses with the viewer's schema and replays to identical
  hashes, but it has not been looked at.
- **M1 is built, and half its gate is met.** `env/src/` has the action codec
  and masks for 32 action types (`actions.ts`), the shared observation
  (`observe.ts`), baselines (`policies.ts`) and the paired evaluation
  (`evaluate.ts`).
  - *Mask test:* passes. Across two live games, under 1% of about 3,300 legal
    choices had no effect, all on tiles or targets that changed in the same
    moment. [measured]
  - *Tuned script beats Nation Impossible in a 5-seat lobby:* **not met.** On
    compact maps against four Impossible nations it won 3 of 200 games, where
    an equal player would win 40. It does beat the simple script from the same
    seat on the same seeds: score 0.170 against 0.086, a difference of
    0.084 +- 0.040. [measured]
  - The nation AI is therefore the stronger yardstick, and beating it is a
    target for the trained agent rather than for a script.
- **Cost of the new parts** on the World map with 25 seats, per game-second:
  engine 52 ms, map grid 14 ms, observation 3 ms, masks 0.9 ms a seat, on one
  cloud core. [measured]
- **The training loop runs end to end** (`alphafront/`, `env/src/actor.ts`):
  game processes feed one learner, PPO with per-head and per-action floors, past
  versions as opponents, saves that survive a crash. A proof run
  (`configs/proof.json`, compact World, 5 seats, 2-minute games, 90 iterations,
  154,000 decisions, a 358,000-weight network) took about 25 minutes on four
  cloud cores and was killed twice on the way. [measured]

  | 200 games each, 20% is even | Wins | 95% interval |
  |---|---|---|
  | Untrained, against four random players | 23% | 18-29% |
  | Trained, against four random players | 85% | 79-89% |
  | Trained, against four of the simple script (`expander`) | 11.5% | 8-17% |

  So it learns, and it is still weaker than a simple script. It has not been
  run on a GPU or on more than one map.
- **Not built yet from the design above:** cloned humans and nations among the
  opponents, the extra value targets (land, placement, survival time), choosing
  a spawn, and the shift from placement to win-only reward on a schedule
  (`reward.win_weight` is a constant).
- **Ready to launch:** `configs/ranked.json` (M3's shape), a benchmark that
  sizes it for the machine, and a supervisor that restarts it after a crash. The
  ranked setup has only run for a few iterations on a CPU.
- **Next:** size and start it on the workstation; human data (M2).
