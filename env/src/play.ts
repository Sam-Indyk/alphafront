/**
 * Plays one lobby of scripted seats from spawn to the end, the same way for
 * the benchmark, the tests and record export, so they cannot drift apart.
 */
import { GameConfig } from "@openfront/engine-api/Schemas";
import { FrontEnv, SeatAction } from "./FrontEnv";
import { Rng } from "./rng";
import { expanderPolicy } from "./scripted";

export interface LobbyOptions {
  gameID: string;
  config: GameConfig;
  seats: number;
  /** Ticks between decisions. 10 is one decision per second of game time. */
  decisionEvery?: number;
  /** Stop after this many ticks past the spawn phase (0 = play to the end). */
  maxTicks?: number;
  /** false: seats spawn and then never act, to time the bare engine. */
  act?: boolean;
}

export interface LobbyTimings {
  spawnMs: number;
  simMs: number;
  policyMs: number;
  gameTicks: number;
  decisions: number;
  intents: number;
}

export interface LobbyResult {
  env: FrontEnv;
  timings: LobbyTimings;
}

/** One generator per seat, so adding a seat does not reshuffle the others. */
export function seatRngs(gameID: string, seats: number): Rng[] {
  return Array.from({ length: seats }, (_, s) =>
    Rng.fromString(`${gameID}/seat/${s}`),
  );
}

export async function createLobby(opts: LobbyOptions): Promise<FrontEnv> {
  const env = await FrontEnv.create({
    gameID: opts.gameID,
    config: opts.config,
    seats: opts.seats,
  });
  env.spawnSeats(Rng.fromString(`${opts.gameID}/spawn`));
  env.finishSpawnPhase();
  return env;
}

/** The actions every live seat's script chooses at this tick. */
export function scriptedActions(env: FrontEnv, rngs: Rng[]): SeatAction[] {
  const actions: SeatAction[] = [];
  for (let seat = 0; seat < rngs.length; seat++) {
    for (const intent of expanderPolicy(env, seat, rngs[seat])) {
      actions.push({ seat, intent });
    }
  }
  return actions;
}

export async function playLobby(opts: LobbyOptions): Promise<LobbyResult> {
  const every = opts.decisionEvery ?? 10;
  const act = opts.act ?? true;

  const t0 = performance.now();
  const env = await createLobby(opts);
  const spawnMs = performance.now() - t0;

  const rngs = seatRngs(opts.gameID, opts.seats);
  const startTick = env.ticks;
  let simMs = 0;
  let policyMs = 0;
  let decisions = 0;
  let intents = 0;

  while (!env.done) {
    const played = env.ticks - startTick;
    if (opts.maxTicks && played >= opts.maxTicks) break;

    let actions: SeatAction[] = [];
    if (act) {
      const p0 = performance.now();
      actions = scriptedActions(env, rngs);
      policyMs += performance.now() - p0;
      decisions += opts.seats;
      intents += actions.length;
    }
    const budget = opts.maxTicks ? opts.maxTicks - played : every;
    const s0 = performance.now();
    env.step(actions, Math.min(every, budget));
    simMs += performance.now() - s0;
  }

  return {
    env,
    timings: {
      spawnMs,
      simMs,
      policyMs,
      gameTicks: env.ticks - startTick,
      decisions,
      intents,
    },
  };
}
