# AlphaFront

An agent for [OpenFront](https://openfront.io) free-for-all, trained on the
game's own open-source engine. `PLAN.md` has the goal, the design and the
milestones. This file is how to run what exists.

## Layout

| Path | What it is |
|---|---|
| `openfront/` | OpenFront, as a git submodule pinned to one commit. Never edited. |
| `env/` | The environment: a headless game with caller-controlled seats, in TypeScript. |
| `af.cmd` | Runs a TypeScript file from this repo against the pinned engine. |
| `.tools/` | Project-local Node and npm. Not in git; see Setup. |

## Setup

OpenFront needs Node 24 (24.15 or newer) and npm 12. Either install them
system-wide, or keep them inside the repo, which is what this machine does:

```powershell
# from the repo root, with any Node 24 zip unpacked to .tools\node
.tools\node\npm.cmd install --prefix .tools\npm12 --ignore-scripts npm@12.1.0
```

Then fetch the engine and its dependencies:

```powershell
git submodule update --init --depth 1
cd openfront
..\.tools\node\node.exe ..\.tools\npm12\node_modules\npm\bin\npm-cli.js ci --ignore-scripts
cd ..
```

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

Type-check with the engine's compiler:

```powershell
cd env; ..\openfront\node_modules\.bin\tsc --noEmit -p tsconfig.json
```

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
