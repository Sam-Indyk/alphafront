/**
 * The properties everything downstream leans on.
 *
 *  - A game is a function of (engine commit, gameID, config, seats, intents).
 *    Self-play data, evaluation pairs and human-game re-simulation all assume
 *    it; if it stops holding, nothing built on the environment means anything.
 *  - Replaying recorded intents reproduces the game. This is the path that
 *    turns archived human games into training data.
 *  - A snapshot resumes into the same future, which is what forking a game
 *    for lookahead or mid-game curricula needs.
 *  - A record round-trips through the schema the real replay viewer parses.
 */
import {
  Difficulty,
  GameMapSize,
  GameMapType,
  GameMode,
  GameType,
} from "@openfront/engine-api/game/GameTypes";
import { Turn } from "@openfront/engine-api/Schemas";
import { GameRecordSchema } from "@openfront/shared/WireSchemas";
import assert from "node:assert/strict";
import { before, test } from "node:test";
import { FrontEnv } from "../src/FrontEnv";
import { createLobby, playLobby, scriptedActions, seatRngs } from "../src/play";
import { publicFfa, rankedFfa } from "../src/presets";

// The engine reports every refused intent; the tests only care about hashes.
before(() => {
  console.debug = () => {};
  console.warn = () => {};
  console.log = () => {};
});

const SEATS = 8;
const TICKS = 600;

/** Small and quick, with nations, tribes and alliances all present. */
const publicLobby = (gameID: string) => ({
  gameID,
  config: publicFfa(GameMapType.Pangaea, { compact: true, maxPlayers: SEATS }),
  seats: SEATS,
  maxTicks: TICKS,
});

function hashList(env: FrontEnv): [number, number][] {
  return [...env.hashes.entries()].sort((a, b) => a[0] - b[0]);
}

test("the same seed and scripts give the same game", async () => {
  const a = await playLobby(publicLobby("AFtest0001"));
  const b = await playLobby(publicLobby("AFtest0001"));
  const ha = hashList(a.env);
  assert.ok(ha.length >= TICKS / 10, "expected a hash every 10 ticks");
  assert.deepEqual(hashList(b.env), ha);
  assert.ok(a.timings.intents > 100, "the scripts should be acting");
});

test("a different seed gives a different game", async () => {
  const a = await playLobby(publicLobby("AFtest0001"));
  const b = await playLobby(publicLobby("AFtest0002"));
  assert.notDeepEqual(hashList(b.env), hashList(a.env));
});

test("the scripted seats use the diplomacy intents", async () => {
  const { env } = await playLobby({ ...publicLobby("AFtest0003"), maxTicks: 1500 });
  const types = new Set<string>();
  for (const turn of env.playedTurns()) {
    for (const intent of turn.intents) types.add(intent.type);
  }
  for (const wanted of ["spawn", "attack", "allianceRequest", "build_unit"]) {
    assert.ok(types.has(wanted), `no ${wanted} intent in 1,500 ticks`);
  }
});

test("replaying the recorded intents reproduces every hash", async () => {
  const live = await playLobby(publicLobby("AFtest0004"));
  const record = live.env.record();

  // Parse it back the way the replay viewer does, then re-run it with no
  // policy in the loop: only the record's own turns.
  const parsed = GameRecordSchema.parse(JSON.parse(JSON.stringify(record)));
  const byNumber = new Map<number, Turn>();
  for (const turn of parsed.turns) byNumber.set(turn.turnNumber, turn);

  const replay = await FrontEnv.create({
    gameID: parsed.info.gameID,
    config: parsed.info.config,
    seats: parsed.info.players.length,
  });
  let checked = 0;
  for (let t = 0; t < parsed.info.num_turns; t++) {
    const turn = byNumber.get(t);
    const actions = (turn?.intents ?? []).map((stamped) => {
      const { clientID, ...intent } = stamped;
      return { seat: replay.seatClientIDs.indexOf(clientID), intent };
    });
    replay.step(actions as never, 1);
    if (turn?.hash !== undefined && turn.hash !== null) {
      assert.equal(replay.hashes.get(t), turn.hash, `hash differs at turn ${t}`);
      checked++;
    }
  }
  assert.ok(checked >= TICKS / 10, `only ${checked} hashes were checked`);
});

test("a snapshot resumes into the same future", async () => {
  const opts = publicLobby("AFtest0005");
  const original = await createLobby(opts);
  const rngs = seatRngs(opts.gameID, SEATS);

  // Play to the snapshot point, then record what the scripts do after it.
  for (let i = 0; i < 30; i++) {
    original.step(scriptedActions(original, rngs), 10);
  }
  const snapshot = original.snapshot();
  const snapshotTick = original.ticks;

  const later: ReturnType<typeof scriptedActions>[] = [];
  for (let i = 0; i < 30; i++) {
    const actions = scriptedActions(original, rngs);
    later.push(actions);
    original.step(actions, 10);
  }

  const restored = await FrontEnv.restore(
    { gameID: opts.gameID, config: opts.config, seats: SEATS },
    snapshot,
  );
  assert.equal(restored.ticks, snapshotTick);
  for (const actions of later) restored.step(actions, 10);

  const after = (env: FrontEnv) =>
    hashList(env).filter(([tick]) => tick >= snapshotTick);
  const expected = after(original);
  assert.ok(expected.length >= 30);
  assert.deepEqual(after(restored), expected);
});

test("the wrapper simulates what upstream's own harness simulates", async () => {
  // Reference: OpenFront's harness at the pinned commit (2f8df64), run inside
  // the submodule with its own compiler settings:
  //
  //   npm run perf:game -- --map pangaea --bots 100 --nations default \
  //       --ticks 600 --seed AFgolden01
  //   -> Final hash: 10597176534455922 (tick 800)
  //
  // If this fails after a submodule bump, re-run that command and update the
  // hash. If it fails without one, the wrapper or its compiler settings have
  // drifted from upstream, and every game it plays is suspect.
  const env = await createLobby({
    gameID: "AFgolden01",
    config: {
      gameMap: GameMapType.Pangaea,
      gameMapSize: GameMapSize.Normal,
      gameMode: GameMode.FFA,
      gameType: GameType.Public,
      difficulty: Difficulty.Medium,
      nations: "default",
      donateGold: false,
      donateTroops: false,
      bots: 100,
      infiniteGold: false,
      infiniteTroops: false,
      instantBuild: false,
      randomSpawn: false,
    },
    seats: 0,
  });
  env.step([], 600);
  assert.equal(env.hashes.get(800), 10597176534455922);
});

test("a ranked lobby seats only the caller's players and the tribes", async () => {
  const env = await createLobby({
    gameID: "AFtest0006",
    config: rankedFfa(GameMapType.Pangaea, { maxPlayers: 4 }),
    seats: 4,
  });
  for (let seat = 0; seat < 4; seat++) {
    const p = env.seatPlayer(seat);
    assert.ok(p !== null && p.isAlive(), `seat ${seat} did not spawn`);
  }
  const types = new Set(env.game.players().map((p) => p.type()));
  assert.deepEqual([...types].sort(), ["BOT", "HUMAN"]);
  assert.equal(env.standings().length, 4);
});
