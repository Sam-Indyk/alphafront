/**
 * The fixed evaluation: how often a player wins, and where it places.
 *
 *   af env/src/evaluate.ts --agent tuned [--versus expander] [--field expander]
 *                          [--suite nations5] [--games 200] [--workers 4]
 *                          [--first-seed 1] [--json out/eval.json]
 *
 * The agent plays seat 0 of `--games` lobbies and `--field` plays the others.
 * With `--versus`, the same lobbies are played again with that player in
 * seat 0. Both start from the same tile on the same seed, so luck in the
 * spawn cancels and the difference is the players.
 *
 * score is the share of opponents outplaced (1 = first, 0 = last, 0.5 = par),
 * the pairwise score ratings use. Opponents are the other seats and nations.
 * Tribes are scenery. Never compare numbers from different suites.
 */
import { Difficulty, GameMapSize, GameMapType, PlayerType } from "@openfront/engine-api/game/GameTypes";
import { GameConfig } from "@openfront/engine-api/Schemas";
import { Player } from "@openfront/engine/game/Game";
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { FrontEnv, SeatAction } from "./FrontEnv";
import { OPENFRONT_ROOT } from "./maps";
import { createLobby, seatRngs } from "./play";
import { POLICIES, Policy, TUNED, TunedParams, tunedPolicy } from "./policies";
import { gameIdFor, publicFfa, rankedFfa } from "./presets";
import { WorldGrid } from "./WorldGrid";

export interface Suite {
  seats: number;
  /** Maps rotate with the seed. */
  maps: readonly GameMapType[];
  config: (map: GameMapType) => GameConfig;
}

const MAPS = [
  GameMapType.Africa,
  GameMapType.Europe,
  GameMapType.Asia,
  GameMapType.SouthAmerica,
] as const;

/** One human seat against four nations, on the ranked clock. */
const againstNations = (difficulty: Difficulty): Suite => ({
  seats: 1,
  maps: MAPS,
  // Not `rankedType`: a ranked game ends as soon as one human is left, which
  // with one seat is at once, and never lets a nation win.
  config: (map) => ({
    ...rankedFfa(map),
    rankedType: undefined,
    nations: 4,
    difficulty,
  }),
});

export const SUITES: Record<string, Suite> = {
  ranked5: { seats: 5, maps: MAPS, config: (map) => rankedFfa(map) },
  public25: {
    seats: 25,
    maps: [GameMapType.World],
    config: (map) => publicFfa(map, { maxPlayers: 25 }),
  },
  nations5: againstNations(Difficulty.Impossible),
  nations5hard: againstNations(Difficulty.Hard),
  /** Small and quick, for parameter searches. Not for reporting. */
  quickNations: {
    ...againstNations(Difficulty.Impossible),
    config: (map) => ({
      ...againstNations(Difficulty.Impossible).config(map),
      gameMapSize: GameMapSize.Compact,
      bots: 100,
    }),
  },
  quick: {
    seats: 5,
    maps: MAPS,
    config: (map) => ({
      ...rankedFfa(map),
      gameMapSize: GameMapSize.Compact,
      bots: 100,
    }),
  },
};

export interface GameResult {
  seed: number;
  map: string;
  won: boolean;
  /** Share of opponents outplaced. */
  score: number;
  landShare: number;
  alive: boolean;
  minutes: number;
}

/** Best first: the winner, then survivors by land, then the dead, latest first. */
function placement(env: FrontEnv, me: Player, deaths: Map<Player, number>): number {
  const rivals = env.game
    .allPlayers()
    .filter((p) => p !== me && p.type() !== PlayerType.Bot);
  const value = (p: Player): [number, number] =>
    p.isAlive() ? [1, p.numTilesOwned()] : [0, deaths.get(p) ?? 0];
  const [aliveMe, valueMe] = value(me);
  let beaten = 0;
  for (const r of rivals) {
    const [alive, v] = value(r);
    if (aliveMe > alive || (aliveMe === alive && valueMe > v)) beaten += 1;
    else if (aliveMe === alive && valueMe === v) beaten += 0.5;
  }
  return rivals.length === 0 ? 1 : beaten / rivals.length;
}

export async function playGame(
  suite: Suite,
  seed: number,
  agent: Policy,
  field: Policy,
): Promise<GameResult> {
  const gameID = gameIdFor(seed);
  const map = suite.maps[seed % suite.maps.length];
  const env = await createLobby({ gameID, config: suite.config(map), seats: suite.seats });
  const rngs = seatRngs(gameID, suite.seats);
  const deaths = new Map<Player, number>();
  const me = env.seatPlayer(0)!;
  const watched = env.game.allPlayers().filter((p) => p.type() !== PlayerType.Bot);

  // The result is settled once the agent is dead: its place cannot change.
  while (!env.done && me.isAlive()) {
    let grid: WorldGrid | undefined;
    const actions: SeatAction[] = [];
    for (let seat = 0; seat < suite.seats; seat++) {
      const player = env.seatPlayer(seat)!;
      if (!player.isAlive()) continue;
      const turn = {
        env,
        seat,
        me: player,
        grid: () => (grid ??= new WorldGrid(env.game)),
        rng: rngs[seat],
      };
      for (const intent of (seat === 0 ? agent : field)(turn)) actions.push({ seat, intent });
    }
    // One decision a second, as the agent will have.
    env.step(actions, 10);
    for (const p of watched) {
      if (!p.isAlive() && !deaths.has(p)) deaths.set(p, env.ticks);
    }
  }
  return {
    seed,
    map,
    won: env.winnerSeat === 0,
    score: env.winnerSeat === 0 ? 1 : placement(env, me, deaths),
    landShare: me.numTilesOwned() / env.game.numLandTiles(),
    alive: me.isAlive(),
    minutes: env.game.elapsedGameSeconds() / 60,
  };
}

/** Mean and 95% half-width. */
export function interval(values: number[]): [number, number] {
  const n = values.length;
  const mean = values.reduce((a, b) => a + b, 0) / n;
  const variance = values.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, n - 1);
  return [mean, 1.96 * Math.sqrt(variance / n)];
}

/** Wilson 95% interval: unlike the normal one, honest near 0% and 100%. */
export function wilson(wins: number, n: number): [number, number] {
  const z2 = 1.96 ** 2;
  const p = wins / n;
  const mid = (p + z2 / (2 * n)) / (1 + z2 / n);
  const half = (1.96 * Math.sqrt((p * (1 - p)) / n + z2 / (4 * n * n))) / (1 + z2 / n);
  return [mid - half, mid + half];
}

const HERE = path.dirname(fileURLToPath(import.meta.url));

/** Plays seeds across processes. Results come back in seed order. */
export function playMany(opts: {
  suite: string;
  seeds: number[];
  agent: string;
  field: string;
  workers: number;
}): Promise<GameResult[]> {
  const queue = [...opts.seeds];
  const results: GameResult[] = [];
  const worker = () =>
    new Promise<void>((resolve, reject) => {
      const child = spawn(
        process.execPath,
        [
          path.join(OPENFRONT_ROOT, "node_modules/tsx/dist/cli.mjs"),
          "--tsconfig",
          path.join(HERE, "../tsconfig.json"),
          fileURLToPath(import.meta.url),
          "--worker",
          JSON.stringify({ suite: opts.suite, agent: opts.agent, field: opts.field }),
        ],
        { stdio: ["pipe", "pipe", "pipe"] },
      );
      let err = "";
      let buffer = "";
      const next = () => {
        const seed = queue.shift();
        if (seed === undefined) child.stdin.end();
        else child.stdin.write(`${seed}\n`);
      };
      child.stderr.on("data", (d) => (err = (err + d).slice(-2000)));
      child.stdout.on("data", (d) => {
        buffer += d;
        const lines = buffer.split("\n");
        buffer = lines.pop()!;
        for (const line of lines) {
          if (!line.startsWith("{")) continue;
          results.push(JSON.parse(line) as GameResult);
          next();
        }
      });
      child.on("error", reject);
      child.on("close", (code) =>
        code === 0 ? resolve() : reject(new Error(`worker failed (exit ${code}): ${err}`)),
      );
      next();
    });
  const n = Math.min(opts.workers, opts.seeds.length);
  return Promise.all(Array.from({ length: n }, worker)).then(() =>
    results.sort((a, b) => a.seed - b.seed),
  );
}

function policy(name: string): Policy {
  if (name.startsWith("tuned:")) {
    // A parameter override, used by the search: tuned:{"reserve":0.3}
    return tunedPolicy({ ...TUNED, ...(JSON.parse(name.slice(6)) as Partial<TunedParams>) });
  }
  const p = POLICIES[name];
  if (p === undefined) throw new Error(`no player "${name}"; have ${Object.keys(POLICIES).join(", ")}`);
  return p;
}

async function serve(spec: { suite: string; agent: string; field: string }): Promise<void> {
  console.warn = console.debug = console.log = () => {};
  const [agent, field] = [policy(spec.agent), policy(spec.field)];
  let buffer = "";
  for await (const chunk of process.stdin) {
    buffer += chunk;
    const lines = buffer.split("\n");
    buffer = lines.pop()!;
    for (const line of lines) {
      const r = await playGame(SUITES[spec.suite], parseInt(line, 10), agent, field);
      process.stdout.write(JSON.stringify(r) + "\n");
    }
  }
}

const pct = (v: number) => `${(100 * v).toFixed(1)}%`;

function report(name: string, games: GameResult[]): void {
  const wins = games.filter((g) => g.won).length;
  const [lo, hi] = wilson(wins, games.length);
  const [score, half] = interval(games.map((g) => g.score));
  const [land] = interval(games.map((g) => g.landShare));
  console.log(
    `${name}: won ${wins}/${games.length} = ${pct(wins / games.length)} (${pct(lo)} to ${pct(hi)}), ` +
      `score ${score.toFixed(3)} +- ${half.toFixed(3)}, land ${pct(land)}, ` +
      `alive at the end ${pct(games.filter((g) => g.alive).length / games.length)}`,
  );
}

async function main(): Promise<void> {
  const argv = process.argv.slice(2);
  const get = (flag: string, fallback: string) => {
    const i = argv.indexOf(flag);
    return i === -1 ? fallback : argv[i + 1];
  };
  if (argv[0] === "--worker") return serve(JSON.parse(argv[1]));

  const suite = get("--suite", "ranked5");
  if (SUITES[suite] === undefined) throw new Error(`no suite "${suite}"; have ${Object.keys(SUITES).join(", ")}`);
  const agent = get("--agent", "tuned");
  const versus = get("--versus", "");
  const field = get("--field", "expander");
  for (const name of [agent, field, ...(versus ? [versus] : [])]) policy(name);
  const count = parseInt(get("--games", "200"), 10);
  const first = parseInt(get("--first-seed", "1"), 10);
  const workers = parseInt(get("--workers", String(os.availableParallelism())), 10);
  const seeds = Array.from({ length: count }, (_, i) => first + i);
  const others = SUITES[suite].seats > 1 ? `, field ${field}` : "";
  console.log(`suite ${suite}${others}, seeds ${first}-${first + count - 1}`);

  const a = await playMany({ suite, seeds, agent, field, workers });
  report(agent, a);
  let b: GameResult[] = [];
  if (versus) {
    b = await playMany({ suite, seeds, agent: versus, field, workers });
    report(versus, b);
    const [d, half] = interval(a.map((g, i) => g.score - b[i].score));
    const [w, whalf] = interval(a.map((g, i) => Number(g.won) - Number(b[i].won)));
    console.log(
      `${agent} minus ${versus}, same seeds: score ${d.toFixed(3)} +- ${half.toFixed(3)}, ` +
        `wins ${pct(w)} +- ${pct(whalf)}`,
    );
  }
  if (count < 200) console.log("Under 200 games: too few to report or to choose between players.");
  const file = get("--json", "");
  if (file) {
    fs.mkdirSync(path.dirname(path.resolve(file)), { recursive: true });
    fs.writeFileSync(file, JSON.stringify({ suite, field, agent, versus, a, b }, null, 1));
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
