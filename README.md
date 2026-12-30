# AlphaFront

An agent for [OpenFront](https://openfront.io) free-for-all, trained on the
game's own open-source engine. `PLAN.md` has the goal, the design and the
milestones. This file is how to run what exists.

## Layout

| Path | What it is |
|---|---|
| `openfront/` | OpenFront, as a git submodule pinned to one commit. Never edited. |
| `env/` | The environment: a headless game with caller-controlled seats, in TypeScript. |
| `alphafront/` | The learner, in Python: network, training updates, league, evaluation. |
| `configs/` | Training runs, one file each. |
| `af.cmd`, `af` | Run a TypeScript file from this repo against the pinned engine (Windows; Linux and macOS). |
| `scripts/setup_env.py` | Sets up a new machine and checks that it works. |
| `.tools/` | Project-local Node and npm. Not in git; see Setup. |

## Setup

One command installs everything and then checks it. It needs git and Python
3.12, and works on Windows, Linux and macOS (`py -3.12` on Windows):

```
python3.12 scripts/setup_env.py           # install, then check
python3.12 scripts/setup_env.py --check   # only check an existing install
```

If the network blocks pytorch.org, add `--torch pypi`.

It puts Node 24 in `.tools/` if the machine has no suitable one, adds npm 12,
fetches the `openfront/` submodule, installs OpenFront's locked dependencies,
makes a `.venv/` with PyTorch, then runs the type-check and all the tests.
Nothing is installed outside the repo.

OpenFront's own instructions say never to use `npm install` there: `npm ci
--ignore-scripts` installs exactly the locked versions and runs no package
scripts.

## Running

```powershell
.\af.cmd --test env\test\env.test.ts                 # 7 tests, about 7 s
.\af.cmd env\src\bench.ts --shape ranked --map africa --seats 5 --ticks 0
.\af.cmd env\src\bench.ts --shape public --map world --seats 50 --ticks 3000
.\af.cmd env\src\benchParallel.ts --workers 1,8,22 --shape ranked --map africa --seats 5
```

`--ticks 0` plays to the end of the game. `--record out\game.json` writes the
game in the format OpenFront's replay viewer loads.

On Linux and macOS the same commands start with `./af` and use forward slashes,
for example `./af --test env/test/env.test.ts`.

`python3.12 scripts/setup_env.py --check` type-checks with the engine's compiler
and runs the tests.

## What the environment guarantees

`env/test/env.test.ts` pins five properties. Everything later (self-play data,
paired evaluation, turning human games into training data, forking a game)
assumes them.

1. The same gameID, config, seats and intents give the same state hashes.
2. Replaying a game's recorded intents reproduces every hash.
3. A snapshot resumes into the same future as the game it was taken from.
4. A record parses with the schema the real replay viewer uses.
5. The wrapper produces the same hash as OpenFront's own perf harness for the
   same seed. The reference hash is in the test, with the command that made it.

## What the agent can do

`env/src/actions.ts` lists every intent a human client can send as a typed
choice, with legality masks, and turns a choice into an intent. Map targets are
16-tile cells (`env/src/WorldGrid.ts`). `env/test/actions.test.ts` plays live
games and checks that what a mask allows takes effect, and that the players it
refuses are refused by the engine. Set `AF_VERBOSE=1` to see how often each
action was tried.

## What the agent sees

`env/src/observe.ts` encodes a game once for all its seats: a row per player, a
list of relations between players (alliances, requests, attacks, embargoes,
borders), a grid of map cells and a few global numbers. `observeSeat` adds one
seat's prices and cooldowns. The feature names are exported next to the code.

## Measuring a player

```
af env/src/evaluate.ts --agent tuned --versus expander --suite ranked5 --games 200
```

`--agent` plays seat 0, `--field` fills the other seats, and `--versus` replays
the same seeds with a second player in seat 0. Players are listed in
`env/src/policies.ts` and lobbies in `SUITES`. `nations5` is one seat against
four of the engine's Impossible nations. The `quick` suites use compact maps
and are for searches, not for reporting.

## Training

```
.venv/bin/python -m alphafront.train --config configs/proof.json --out runs/proof
.venv/bin/python -m alphafront.evaluate --net runs/proof/latest.pt --field random --games 200
```

On Windows it is `.venv\Scripts\python.exe`. Run the first command again to carry
on from the last save; if that save is damaged, the one before it is used. Games
in progress are not saved, so a resumed run starts new ones. `--set ppo.lr=1e-4`
changes one value of a config, and every iteration adds a line to
`runs/<name>/log.jsonl`.

Node processes (`env/src/actor.ts`) play several games each and send every
observation to one Python process, which answers for all seats in one batch. All
seats learn, except those a past snapshot plays. `mix` in the log is how often
each action was chosen: watch it for actions that vanish.

### A long run on a new machine

```
.venv/bin/python -m alphafront.benchmark --config configs/ranked.json --write configs/ranked-here.json
.venv/bin/python -m alphafront.launch --config configs/ranked-here.json --out runs/ranked
```

`configs/ranked.json` is the ranked free-for-all on one map, M3's shape. The
benchmark plays real games to find how many this machine should run at once and
the biggest network that learns as fast as they are played, then writes the
sizes it picked. `launch` runs the training and starts it again from the last
save when it crashes or hangs. To survive a restart of the machine too, start
the same `launch` command at login or boot. Two trainers cannot share a run's
directory.

A process playing two full-size games needs about 0.5 GB of memory. [measured]

What the learner does not do yet: choose where to spawn (seats spawn at random,
as in the evaluation), offer more than 32 of a seat's units for one action, or
move warships that sit in a different sea from its first one.

## Two traps already hit

- **The engine must compile here as it does upstream.** `env/tsconfig.json`
  extends OpenFront's compiler options and lists the engine's sources in
  `include`. tsx applies a tsconfig only to files it includes; without that
  line the engine compiles with defaults, class fields initialise in a
  different order, and the nation AI crashes on its first tick. Property 5
  above is the guard.
- **Bumping the submodule changes the game.** A record only replays on the
  commit that played it. After a bump, re-run the tests, regenerate the
  reference hash in property 5, and re-check `env/src/presets.ts` against
  `openfront/src/server/MapPlaylist.ts`.

## Licence note

OpenFront's code is AGPL v3 and its `proprietary/` assets are all rights
reserved. This repo links to it as a submodule and copies none of it.
