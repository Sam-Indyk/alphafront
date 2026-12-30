/**
 * The observation must be a pure function of the game state, and correct.
 *
 *  - Looking must not change the game, or a game played by the agent would not
 *    replay.
 *  - A restored snapshot must look the same as the game it was taken from.
 *  - The facts in it are compared with the engine's own answers.
 */
import { GameMapType, UnitType } from "@openfront/engine-api/game/GameTypes";
import assert from "node:assert/strict";
import { before, test } from "node:test";
import { SeatActions } from "../src/actions";
import { FrontEnv } from "../src/FrontEnv";
import {
  CELL_FEATURES,
  observeSeat,
  Observer,
  PLAYER_FEATURES,
  RELATION_FEATURES,
  SEAT_FEATURES,
  TOP_OWNERS,
  WorldObservation,
} from "../src/observe";
import { createLobby } from "../src/play";
import { publicFfa } from "../src/presets";
import { randomPolicy } from "../src/randomPolicy";
import { Rng } from "../src/rng";
import { WorldGrid } from "../src/WorldGrid";

before(() => {
  console.debug = () => {};
  console.warn = () => {};
  console.log = () => {};
});

const SEATS = 8;
const lobby = (gameID: string) => ({
  gameID,
  seats: SEATS,
  // Rich, so ships, nukes and fallout all appear.
  config: {
    ...publicFfa(GameMapType.World, { compact: true, maxPlayers: SEATS }),
    infiniteGold: true,
    bots: 60,
  },
});

const look = (env: FrontEnv) => new Observer(env.game).observe(new WorldGrid(env.game));

/** Random legal play. `each` runs before every decision. */
async function play(gameID: string, decisions: number, each: (env: FrontEnv) => void) {
  const env = await createLobby(lobby(gameID));
  const rng = Rng.fromString(gameID);
  for (let d = 0; d < decisions && !env.done; d++) {
    each(env);
    const grid = new WorldGrid(env.game);
    const actions = [];
    for (let seat = 0; seat < SEATS; seat++) {
      const a = new SeatActions(grid, env.seatPlayer(seat));
      const intent = a.decode(randomPolicy(a, rng));
      if (intent !== null) actions.push({ seat, intent });
    }
    env.step(actions, 5);
  }
  return env;
}

test("looking at a game does not change it", async () => {
  const blind = await play("AFobsBlnd1", 80, () => {});
  const seen = await play("AFobsBlnd1", 80, (env) => {
    look(env);
    for (let s = 0; s < SEATS; s++) observeSeat(env.game, env.seatPlayer(s));
  });
  assert.ok(blind.hashes.size > 30);
  assert.deepEqual([...seen.hashes], [...blind.hashes]);
});

test("a restored snapshot looks the same", async () => {
  const env = await play("AFobsSnap1", 100, () => {});
  const twin = await FrontEnv.restore(lobby("AFobsSnap1"), env.snapshot());
  assert.deepEqual(look(twin), look(env));
  for (let s = 0; s < SEATS; s++) {
    assert.deepEqual(
      observeSeat(twin.game, twin.seatPlayer(s)),
      observeSeat(env.game, env.seatPlayer(s)),
    );
  }
});

test("the numbers agree with the engine and stay in range", async () => {
  const seen = new Set<string>();
  await play("AFobsFact1", 220, (env) => {
    const { game } = env;
    const o = look(env);
    const player = (row: number, f: (typeof PLAYER_FEATURES)[number]) =>
      o.players[row * PLAYER_FEATURES.length + PLAYER_FEATURES.indexOf(f)];
    const edges = new Map<string, (f: (typeof RELATION_FEATURES)[number]) => number>();
    for (let i = 0; i < o.numRelations; i++) {
      edges.set(`${o.pairs[i * 2]}>${o.pairs[i * 2 + 1]}`, (f) =>
        o.relations[i * RELATION_FEATURES.length + RELATION_FEATURES.indexOf(f)]);
    }
    assert.equal(edges.size, o.numRelations, "a pair appears once");

    for (const [name, values] of Object.entries(o)) {
      if (!(values instanceof Float32Array)) continue;
      // Troop growth goes below zero for a player over its cap.
      for (const v of values) {
        assert.ok(Number.isFinite(v) && v >= -1 && v <= 3, `${name} holds ${v}`);
      }
    }
    for (const p of game.allPlayers()) {
      assert.equal(player(p.smallID(), "alive"), p.isAlive() ? 1 : 0);
    }
    const near = (a: number, b: number) => assert.ok(Math.abs(a - b) < 1e-5, `${a} vs ${b}`);
    for (const p of game.players()) {
      near(player(p.smallID(), "landShare"), p.numTilesOwned() / game.numLandTiles());
      for (const q of game.players()) {
        if (p === q) continue;
        const e = edges.get(`${p.smallID()}>${q.smallID()}`);
        const has = (f: (typeof RELATION_FEATURES)[number]) => (e?.(f) ?? 0) > 0;
        assert.equal(has("allied"), p.isAlliedWith(q));
        assert.equal(has("embargo"), p.hasEmbargoAgainst(q));
        assert.equal(has("targeting"), p.targets().includes(q));
        assert.equal(has("attacking"), p.outgoingAttacks().some((a) => a.target() === q));
      }
    }
    for (const f of RELATION_FEATURES) {
      if ([...edges.values()].some((e) => e(f) > 0)) seen.add(f);
    }
    checkMap(o, env);
    CELL_FEATURES.forEach((f, i) => {
      for (let c = 0; c < o.cols * o.rows; c++) {
        if (o.cells[c * CELL_FEATURES.length + i] > 0) {
          seen.add(f);
          break;
        }
      }
    });
  });
  // Terrain this map lacks, and a state that needs both sides to act.
  const absent = [...RELATION_FEATURES, ...CELL_FEATURES].filter((f) => !seen.has(f));
  assert.deepEqual(absent.filter((f) => !["impassable", "wantsExtension"].includes(f)), []);
});

function checkMap(o: WorldObservation, env: FrontEnv): void {
  const F = CELL_FEATURES.length;
  const levels = new Map<UnitType, number>();
  for (const u of env.game.units(UnitType.City)) {
    levels.set(u.type(), (levels.get(u.type()) ?? 0) + u.level());
  }
  let cities = 0;
  for (let c = 0; c < o.cols * o.rows; c++) {
    cities += o.cells[c * F + CELL_FEATURES.indexOf("levels:City")] * 10;
    let held = 0;
    for (let k = 0; k < TOP_OWNERS; k++) held += o.shares[c * TOP_OWNERS + k];
    assert.ok(held <= 1 + 1e-6);
  }
  assert.ok(Math.abs(cities - (levels.get(UnitType.City) ?? 0)) < 0.01, "city levels");
}

test("a seat sees its own prices and nothing when it is dead", async () => {
  const env = await createLobby({
    ...lobby("AFobsSeat1"),
    config: { ...lobby("AFobsSeat1").config, infiniteGold: false },
  });
  const v = observeSeat(env.game, env.seatPlayer(0));
  assert.equal(v.length, SEAT_FEATURES.length);
  assert.equal(v[0], 1);
  assert.ok(v[SEAT_FEATURES.indexOf("price:MIRV")] > v[SEAT_FEATURES.indexOf("price:City")]);
  assert.equal(v[SEAT_FEATURES.indexOf("affordable:MIRV")], 0);
  assert.ok(observeSeat(env.game, null).every((x) => x === 0));
});
