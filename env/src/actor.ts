/**
 * Plays many games for a learner in another process.
 *
 * The learner (Python) starts this with a JSON config argument, then the two
 * take turns: the actor writes one frame holding every game's observation and
 * waits for one frame holding a choice for every seat it listed. All network
 * inference happens on the learner's side in one batch, because a policy copy
 * per worker measured four times slower in polytopia-zero.
 *
 * Frame, both ways, little endian:
 *   uint32 header bytes, uint32 body bytes, header (JSON), body
 * The header lists arrays as [name, dtype, shape]; the body is their bytes,
 * each padded to 8. The first frame is a header describing the features.
 *
 * Seats spawn at random, as they do in the evaluation. Choosing a spawn is an
 * action type the learner does not train yet.
 */
import { GameMapSize, PlayerType, UnitType } from "@openfront/engine-api/game/GameTypes";
import { GameConfig } from "@openfront/engine-api/Schemas";
import { Attack, Player, Unit } from "@openfront/engine/game/Game";
import {
  ACTION_TYPES,
  ACTIONS,
  ActionType,
  AMOUNTS,
  CHAT_KEYS,
  Choice,
  EMOJIS,
  SeatActions,
} from "./actions";
import { FrontEnv, SeatAction } from "./FrontEnv";
import { resolveMap } from "./maps";
import {
  CELL_FEATURES,
  GLOBAL_FEATURES,
  observeSeat,
  Observer,
  PLAYER_FEATURES,
  RELATION_FEATURES,
  SEAT_FEATURES,
  TOP_OWNERS,
  WorldObservation,
} from "./observe";
import { createLobby, seatRngs } from "./play";
import { POLICIES, Policy } from "./policies";
import { gameIdFor, publicFfa, rankedFfa } from "./presets";
import { Rng } from "./rng";
import { WorldGrid } from "./WorldGrid";

export interface ActorConfig {
  /** Games in progress at once. */
  games: number;
  /** Seats the learner plays, and seats in all; `field` plays the rest. */
  learners: number;
  seats: number;
  field: string;
  map: string;
  compact: boolean;
  /** Game clock in minutes. */
  minutes: number;
  tribes: number;
  /** Seeds are first, first + stride, ...; `count` of them, or endless if 0. */
  firstSeed: number;
  stride: number;
  count: number;
}

const typesWith = (arg: string) =>
  ACTION_TYPES.filter((t) => (ACTIONS[t] as readonly string[]).includes(arg));
export const PLAYER_TYPES = typesWith("player");
export const CELL_TYPES = typesWith("cell").filter((t) => t !== "spawn");
export const OWN_TYPES = typesWith("own");
/** Own units or attacks offered per type. The rest are not offered. */
export const MAX_OWN = 32;
export const OWN_FEATURES = ["size", "city", "defensePost", "sam", "silo", "port", "factory", "warship", "boat", "attack"] as const;
const OWN_KIND = [
  UnitType.City, UnitType.DefensePost, UnitType.SAMLauncher, UnitType.MissileSilo,
  UnitType.Port, UnitType.Factory, UnitType.Warship, UnitType.TransportShip,
];

type Typed = Float32Array | Int32Array | Uint8Array;

export function encodeFrame(header: object, arrays: [string, Typed, number[]][]): Buffer {
  const parts: Buffer[] = [];
  const list = arrays.map(([name, data, shape]) => {
    const dtype = data instanceof Float32Array ? "f4" : data instanceof Int32Array ? "i4" : "u1";
    const bytes = Buffer.from(data.buffer, data.byteOffset, data.byteLength);
    parts.push(bytes, Buffer.alloc((8 - (bytes.length % 8)) % 8));
    return [name, dtype, shape];
  });
  const head = Buffer.from(JSON.stringify({ ...header, arrays: list }));
  const body = Buffer.concat(parts);
  const size = Buffer.alloc(8);
  size.writeUInt32LE(head.length, 0);
  size.writeUInt32LE(body.length, 4);
  return Buffer.concat([size, head, body]);
}

/** One bit per entry, first entry in the high bit, as numpy.unpackbits reads. */
export function packBits(mask: Uint8Array): Uint8Array {
  const out = new Uint8Array(Math.ceil(mask.length / 8));
  for (let i = 0; i < mask.length; i++) if (mask[i]) out[i >> 3] |= 128 >> (i & 7);
  return out;
}

interface SeatView {
  seat: number;
  actions: SeatActions;
  /** Warships in the first one's sea; see `offered`. */
  own: Map<ActionType, number[]>;
}

/** How a seat's game ended, sent once. */
interface Ending {
  seat: number;
  score: number;
  won: boolean;
  land: number;
  seed: number;
  minutes: number;
}

class Table {
  private observer: Observer;
  private rngs: Rng[];
  private views: SeatView[] = [];
  private grid: WorldGrid | undefined;
  private deaths = new Map<Player, number>();
  private ended = new Set<number>();
  readonly rivals: Player[];

  private constructor(
    readonly env: FrontEnv,
    readonly seed: number,
    private readonly cfg: ActorConfig,
    private readonly field: Policy,
  ) {
    this.observer = new Observer(env.game);
    this.rngs = seatRngs(env.options.gameID, cfg.seats);
    this.rivals = env.game.allPlayers().filter((p) => p.type() !== PlayerType.Bot);
  }

  static async open(cfg: ActorConfig, seed: number): Promise<Table> {
    const map = resolveMap(cfg.map);
    const config: GameConfig = {
      ...rankedFfa(map, { maxPlayers: cfg.seats }),
      gameMapSize: cfg.compact ? GameMapSize.Compact : GameMapSize.Normal,
      publicGameModifiers: publicFfa(map, { compact: cfg.compact }).publicGameModifiers,
      maxTimerValue: cfg.minutes,
      bots: cfg.tribes,
    };
    const env = await createLobby({ gameID: gameIdFor(seed), config, seats: cfg.seats });
    return new Table(env, seed, cfg, POLICIES[cfg.field]);
  }

  get over(): boolean {
    return this.ended.size === this.cfg.learners;
  }

  /** Observation arrays, and the learner seats waiting for a choice. */
  observe(): { world: WorldObservation; seats: SeatView[] } {
    const { env, cfg } = this;
    this.grid = new WorldGrid(env.game);
    this.views = [];
    for (let seat = 0; seat < cfg.learners; seat++) {
      const me = env.seatPlayer(seat);
      if (me === null || !me.isAlive()) continue;
      const actions = new SeatActions(this.grid, me);
      this.views.push({ seat, actions, own: offered(actions, env) });
    }
    return { world: this.observer.observe(this.grid), seats: this.views };
  }

  /** Plays one second. `choices` match the seats of the last `observe`. */
  step(choices: Choice[]): Ending[] {
    const { env, cfg } = this;
    const out: SeatAction[] = [];
    this.views.forEach((v, i) => {
      const c = choices[i];
      if (c.own !== undefined) c.own = v.own.get(c.type)![c.own];
      const intent = v.actions.decode(c);
      if (intent !== null) out.push({ seat: v.seat, intent });
    });
    for (let seat = cfg.learners; seat < cfg.seats; seat++) {
      const me = env.seatPlayer(seat);
      if (me === null || !me.isAlive()) continue;
      const turn = { env, seat, me, grid: () => this.grid!, rng: this.rngs[seat] };
      for (const intent of this.field(turn)) out.push({ seat, intent });
    }
    env.step(out, 10);
    for (const p of this.rivals) {
      if (!p.isAlive() && !this.deaths.has(p)) this.deaths.set(p, env.ticks);
    }
    const endings: Ending[] = [];
    for (let seat = 0; seat < cfg.learners; seat++) {
      const me = env.seatPlayer(seat)!;
      if (this.ended.has(seat) || (me.isAlive() && !env.done)) continue;
      this.ended.add(seat);
      const won = env.winnerSeat === seat;
      endings.push({
        seat,
        won,
        score: won ? 1 : placement(env, me, this.rivals, this.deaths),
        land: me.numTilesOwned() / env.game.numLandTiles(),
        seed: this.seed,
        minutes: env.game.elapsedGameSeconds() / 60,
      });
    }
    return endings;
  }
}

/** Share of rivals outplaced: survivors by land, then the dead, latest first. */
export function placement(
  env: FrontEnv,
  me: Player,
  rivals: readonly Player[],
  deaths: ReadonlyMap<Player, number>,
): number {
  const rank = (p: Player) => (p.isAlive() ? 1e9 + p.numTilesOwned() : (deaths.get(p) ?? env.ticks));
  const mine = rank(me);
  let beaten = 0;
  let n = 0;
  for (const r of rivals) {
    if (r === me) continue;
    n++;
    const theirs = rank(r);
    beaten += mine > theirs ? 1 : mine === theirs ? 0.5 : 0;
  }
  return n === 0 ? 1 : beaten / n;
}

/**
 * Which of a seat's own units each type offers, as indices into
 * `ownTargets`. Ships are limited to the first ship's sea, so that one map of
 * legal cells serves all of them.
 */
function offered(a: SeatActions, env: FrontEnv): Map<ActionType, number[]> {
  const out = new Map<ActionType, number[]>();
  for (const type of OWN_TYPES) {
    if (!a.typeLegal(type)) continue;
    const list = a.ownTargets(type);
    let keep = list.map((_, i) => i);
    if (type === "moveWarship") {
      const sea = env.game.getWaterComponent((list[0] as Unit).tile());
      keep = keep.filter((i) => i === 0 || (sea !== null && env.game.hasWaterComponent((list[i] as Unit).tile(), sea)));
    }
    out.set(type, keep.slice(0, MAX_OWN));
  }
  return out;
}

function describeOwn(target: Unit | Attack, me: Player, env: FrontEnv, grid: WorldGrid) {
  const f = new Float32Array(OWN_FEATURES.length);
  if ("attacker" in target) {
    f[0] = target.troops() / Math.max(1, me.troops());
    f[OWN_FEATURES.length - 1] = 1;
    const t = target.target();
    return { f, cell: -1, row: t.smallID() };
  }
  f[0] = target.type() === UnitType.TransportShip ? target.troops() / Math.max(1, me.troops()) : target.level() / 10;
  const kind = OWN_KIND.indexOf(target.type());
  if (kind !== -1) f[1 + kind] = 1;
  return { f, cell: grid.cellOf(target.tile()), row: env.game.ownerID(target.tile()) };
}

/** Everything the learner needs for one table, as named arrays. */
export function tableArrays(prefix: string, table: Table): { seats: number; meta: object; arrays: [string, Typed, number[]][] } {
  const { world: w, seats } = table.observe();
  const n = seats.length;
  const cells = w.cols * w.rows;
  const P = w.numPlayers;
  const row = new Int32Array(n);
  const self = new Float32Array(n * SEAT_FEATURES.length);
  const types = new Uint8Array(n * ACTION_TYPES.length);
  const players = new Uint8Array(n * PLAYER_TYPES.length * P);
  const cellBytes = Math.ceil(cells / 8);
  const cellMasks = new Uint8Array(n * CELL_TYPES.length * cellBytes);
  const own = new Float32Array(n * OWN_TYPES.length * MAX_OWN * OWN_FEATURES.length);
  const ownAt = new Int32Array(n * OWN_TYPES.length * MAX_OWN * 2).fill(-1);
  const ownCount = new Int32Array(n * OWN_TYPES.length);
  const land = new Float32Array(n);
  seats.forEach((v, i) => {
    const me = table.env.seatPlayer(v.seat)!;
    row[i] = me.smallID();
    land[i] = me.numTilesOwned() / table.env.game.numLandTiles();
    self.set(observeSeat(table.env.game, me), i * SEAT_FEATURES.length);
    const legal = v.actions.typeMask();
    types.set(legal, i * ACTION_TYPES.length);
    PLAYER_TYPES.forEach((t, k) => {
      if (legal[ACTION_TYPES.indexOf(t)]) players.set(v.actions.playerMask(t), (i * PLAYER_TYPES.length + k) * P);
    });
    CELL_TYPES.forEach((t, k) => {
      if (!legal[ACTION_TYPES.indexOf(t)]) return;
      const mask = v.actions.cellMask(t, t === "moveWarship" ? 0 : undefined);
      cellMasks.set(packBits(mask), (i * CELL_TYPES.length + k) * cellBytes);
    });
    OWN_TYPES.forEach((t, k) => {
      const keep = v.own.get(t);
      if (keep === undefined) return;
      ownCount[i * OWN_TYPES.length + k] = keep.length;
      keep.forEach((j, slot) => {
        const d = describeOwn(v.actions.ownTargets(t)[j], me, table.env, v.actions.grid);
        const at = (i * OWN_TYPES.length + k) * MAX_OWN + slot;
        own.set(d.f, at * OWN_FEATURES.length);
        ownAt.set([d.cell, d.row], at * 2);
      });
    });
  });
  const E = w.numRelations;
  return {
    seats: n,
    meta: { seed: table.seed, tick: w.tick, cols: w.cols, rows: w.rows, seats: seats.map((v) => v.seat) },
    arrays: [
      ["players", w.players, [P, PLAYER_FEATURES.length]],
      ["pairs", w.pairs, [E, 2]],
      ["relations", w.relations, [E, RELATION_FEATURES.length]],
      ["cells", w.cells, [cells, CELL_FEATURES.length]],
      ["owners", w.owners, [cells, TOP_OWNERS]],
      ["shares", w.shares, [cells, TOP_OWNERS]],
      ["globals", w.globals, [GLOBAL_FEATURES.length]],
      ["row", row, [n]],
      ["self", self, [n, SEAT_FEATURES.length]],
      ["land", land, [n]],
      ["type_mask", types, [n, ACTION_TYPES.length]],
      ["player_mask", players, [n, PLAYER_TYPES.length, P]],
      ["cell_mask", cellMasks, [n, CELL_TYPES.length, cellBytes]],
      ["own", own, [n, OWN_TYPES.length, MAX_OWN, OWN_FEATURES.length]],
      ["own_at", ownAt, [n, OWN_TYPES.length, MAX_OWN, 2]],
      ["own_count", ownCount, [n, OWN_TYPES.length]],
    ].map(([name, data, shape]) => [prefix + (name as string), data as Typed, shape as number[]]),
  };
}

/** What the learner needs to build a network that fits. */
export const SPEC = {
  types: ACTION_TYPES,
  args: ACTIONS,
  playerTypes: PLAYER_TYPES,
  cellTypes: CELL_TYPES,
  ownTypes: OWN_TYPES,
  maxOwn: MAX_OWN,
  amounts: AMOUNTS.length,
  emojis: EMOJIS,
  chats: CHAT_KEYS.length,
  topOwners: TOP_OWNERS,
  playerFeatures: PLAYER_FEATURES,
  relationFeatures: RELATION_FEATURES,
  cellFeatures: CELL_FEATURES,
  globalFeatures: GLOBAL_FEATURES,
  seatFeatures: SEAT_FEATURES,
  ownFeatures: OWN_FEATURES,
};

/** Reads exact byte counts from stdin. Resolves null at the end of input. */
function reader(): (n: number) => Promise<Buffer | null> {
  const chunks = process.stdin[Symbol.asyncIterator]() as AsyncIterator<Buffer>;
  let held = Buffer.alloc(0);
  return async (n) => {
    while (held.length < n) {
      const next = await chunks.next();
      if (next.done) return null;
      held = Buffer.concat([held, next.value]);
    }
    const out = held.subarray(0, n);
    held = held.subarray(n);
    return out;
  };
}

const write = (b: Buffer) =>
  new Promise<void>((resolve, reject) =>
    process.stdout.write(b, (e) => (e ? reject(e) : resolve())),
  );

async function main(): Promise<void> {
  console.log = console.warn = console.debug = console.info = () => {};
  // The learner has gone, which is how it stops us.
  process.stdout.on("error", () => process.exit(0));
  const cfg = JSON.parse(process.argv[2]) as ActorConfig;
  if (POLICIES[cfg.field] === undefined) throw new Error(`no player "${cfg.field}"`);
  if (cfg.learners < 1 || cfg.learners > cfg.seats) throw new Error("learners must be 1 to seats");
  // A ranked game ends at once with one human in it.
  if (cfg.seats < 2) throw new Error("a lobby needs at least 2 seats");
  await write(encodeFrame({ spec: SPEC }, []));

  let opened = 0;
  const open = async () => {
    if (cfg.count && opened >= cfg.count) return null;
    return Table.open(cfg, cfg.firstSeed + cfg.stride * opened++);
  };
  const tables: (Table | null)[] = [];
  for (let i = 0; i < cfg.games; i++) tables.push(await open());

  const read = reader();
  let endings: (Ending & { table: number })[] = [];
  for (;;) {
    const live = tables.flatMap((t, i) => (t === null ? [] : [i]));
    const views = live.map((i) => tableArrays(`${i}/`, tables[i]!));
    await write(
      encodeFrame(
        { endings, tables: live.map((i, k) => ({ table: i, ...views[k].meta })) },
        views.flatMap((v) => v.arrays),
      ),
    );
    endings = [];
    if (live.length === 0) return;

    const size = await read(4);
    if (size === null) return;
    const body = await read(size.readUInt32LE(0));
    if (body === null) return;
    // Seven int32 per seat, in the order sent: the type, then its arguments.
    const picks = new Int32Array(new Uint8Array(body).buffer);
    let at = 0;
    for (let k = 0; k < live.length; k++) {
      const i = live[k];
      const choices: Choice[] = [];
      for (let s = 0; s < views[k].seats; s++, at += 7) {
        const type = ACTION_TYPES[picks[at]];
        const c: Choice = { type };
        const args = ACTIONS[type] as readonly string[];
        if (args.includes("player")) c.player = picks[at + 1];
        if (args.includes("own")) c.own = picks[at + 2];
        if (args.includes("cell")) c.cell = picks[at + 3];
        if (args.includes("amount")) c.amount = picks[at + 4];
        if (args.includes("emoji")) c.emoji = picks[at + 5];
        if (args.includes("chat")) c.chat = picks[at + 6];
        choices.push(c);
      }
      for (const e of tables[i]!.step(choices)) endings.push({ table: i, ...e });
      if (tables[i]!.over) tables[i] = await open();
    }
  }
}

main().then(
  () => process.exit(0),
  (err) => {
    process.stderr.write(`${err?.stack ?? err}\n`);
    process.exit(1);
  },
);
