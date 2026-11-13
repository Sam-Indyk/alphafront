/**
 * Plays one lobby of scripted seats and reports how fast the engine ran.
 *
 *   af env/src/bench.ts [--shape public|ranked] [--map world] [--compact]
 *                       [--seats 50] [--ticks 3000] [--seed 1] [--no-act]
 *                       [--json] [--record out/game.json]
 *
 * --ticks 0 plays to the end of the game. --no-act spawns the seats and then
 * leaves them idle, which times the bare engine. --record writes the game in
 * the format OpenFront's replay viewer loads.
 */
import fs from "node:fs";
import path from "node:path";
import { resolveMap } from "./maps";
import { playLobby } from "./play";
import { gameIdFor, publicFfa, rankedFfa } from "./presets";

interface Args {
  shape: "public" | "ranked";
  map: string;
  compact: boolean;
  seats: number;
  ticks: number;
  seed: number;
  act: boolean;
  json: boolean;
  record: string | null;
}

function parseArgs(argv: string[]): Args {
  const a: Args = {
    shape: "public",
    map: "world",
    compact: false,
    seats: 50,
    ticks: 3000,
    seed: 1,
    act: true,
    json: false,
    record: null,
  };
  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i];
    const value = () => {
      const v = argv[++i];
      if (v === undefined) throw new Error(`missing value for ${flag}`);
      return v;
    };
    switch (flag) {
      case "--shape": {
        const v = value();
        if (v !== "public" && v !== "ranked") {
          throw new Error(`--shape must be public or ranked, got ${v}`);
        }
        a.shape = v;
        break;
      }
      case "--map":
        a.map = value();
        break;
      case "--compact":
        a.compact = true;
        break;
      case "--seats":
        a.seats = parseInt(value(), 10);
        break;
      case "--ticks":
        a.ticks = parseInt(value(), 10);
        break;
      case "--seed":
        a.seed = parseInt(value(), 10);
        break;
      case "--no-act":
        a.act = false;
        break;
      case "--json":
        a.json = true;
        break;
      case "--record":
        a.record = value();
        break;
      default:
        throw new Error(`unknown argument: ${flag}`);
    }
  }
  return a;
}

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  // The engine logs every refused intent and failed spawn; none of it is ours.
  console.debug = () => {};
  console.warn = () => {};
  const log = console.log;
  console.log = () => {};

  const map = resolveMap(args.map);
  const config =
    args.shape === "ranked"
      ? rankedFfa(map, { maxPlayers: args.seats })
      : publicFfa(map, { compact: args.compact, maxPlayers: args.seats });
  const gameID = gameIdFor(args.seed);

  const wall0 = performance.now();
  const { env, timings } = await playLobby({
    gameID,
    config,
    seats: args.seats,
    maxTicks: args.ticks,
    act: args.act,
  });
  const wallMs = performance.now() - wall0;

  const mem = process.memoryUsage();
  const standings = env.standings();
  let lastHashTick = -1;
  for (const tick of env.hashes.keys()) {
    if (tick > lastHashTick) lastHashTick = tick;
  }
  const result = {
    shape: args.shape,
    map,
    compact: args.compact,
    seats: args.seats,
    act: args.act,
    gameID,
    gameTicks: timings.gameTicks,
    ticksPerSec: Math.round(timings.gameTicks / (timings.simMs / 1000)),
    simMs: Math.round(timings.simMs),
    policyMs: Math.round(timings.policyMs),
    policyUsPerDecision:
      timings.decisions > 0
        ? Math.round((timings.policyMs * 1000) / timings.decisions)
        : 0,
    intents: timings.intents,
    spawnMs: Math.round(timings.spawnMs),
    wallMs: Math.round(wallMs),
    rssMB: Math.round(mem.rss / 1024 / 1024),
    heapMB: Math.round(mem.heapUsed / 1024 / 1024),
    playersAlive: env.game.players().length,
    seatsAlive: standings.filter((s) => s.alive).length,
    done: env.done,
    winnerSeat: env.winnerSeat,
    lastHash:
      lastHashTick >= 0 ? `${env.hashes.get(lastHashTick)}@${lastHashTick}` : null,
  };

  if (args.record !== null) {
    fs.mkdirSync(path.dirname(args.record), { recursive: true });
    fs.writeFileSync(args.record, JSON.stringify(env.record()));
  }

  if (args.json) {
    log(JSON.stringify(result));
    return;
  }
  log(
    `${result.shape} ${result.map}${result.compact ? " compact" : ""}, ` +
      `${result.seats} seats${result.act ? "" : " (idle)"}, game ${gameID}`,
  );
  log(
    `  ${result.gameTicks} ticks in ${result.simMs} ms of engine time: ` +
      `${result.ticksPerSec} ticks/s`,
  );
  log(
    `  scripted seats: ${result.policyMs} ms total, ` +
      `${result.policyUsPerDecision} us per decision, ${result.intents} intents`,
  );
  log(
    `  setup and spawn phase ${result.spawnMs} ms, wall ${result.wallMs} ms, ` +
      `rss ${result.rssMB} MB, heap ${result.heapMB} MB`,
  );
  log(
    `  players alive ${result.playersAlive}, seats alive ${result.seatsAlive}/` +
      `${result.seats}, done ${result.done}, winner seat ${result.winnerSeat}`,
  );
  log(`  last hash ${result.lastHash}`);
  if (args.record !== null) log(`  record written to ${args.record}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
