/**
 * What the network sees.
 *
 * OpenFront has no fog: every client receives every player's troops, gold,
 * attacks and alliances. So one observation serves every seat in a game, and a
 * seat adds only which player it is, a few private cooldowns and its masks
 * (`SeatActions`). Everything here is in the updates a real client gets.
 *
 * Shapes, for P player rows, E relations and C map cells:
 *   players    P x PLAYER_FEATURES   row = smallID; row 0 is unclaimed land
 *   relations  E x RELATION_FEATURES with `pairs` E x 2 (from row, to row)
 *   cells      C x CELL_FEATURES
 *   owners     C x TOP_OWNERS        rows of the players holding most of a cell
 *   shares     C x TOP_OWNERS        the share of the cell each one holds
 *   globals    GLOBAL_FEATURES
 *
 * Amounts are on a log scale or are shares, so values stay near [0, 1.5].
 *
 * Not included: quick-chat lines. The engine passes them on and keeps no
 * history, and most are private to two players.
 */
import { AllPlayers, PlayerType, TerrainType, UnitType } from "@openfront/engine-api/game/GameTypes";
import { flattenedEmojiTable } from "@openfront/engine-api/Schemas";
import { Game, Player } from "@openfront/engine/game/Game";
import { CELL, WorldGrid } from "./WorldGrid";

export const TOP_OWNERS = 4;

const STRUCTURES = [
  UnitType.City,
  UnitType.DefensePost,
  UnitType.SAMLauncher,
  UnitType.MissileSilo,
  UnitType.Port,
  UnitType.Factory,
] as const;
const MOBILE = [UnitType.Warship, UnitType.TransportShip, UnitType.TradeShip] as const;
const NUKES = [UnitType.AtomBomb, UnitType.HydrogenBomb, UnitType.MIRV, UnitType.MIRVWarhead];
const PRICED = [
  ...STRUCTURES,
  UnitType.Warship,
  UnitType.AtomBomb,
  UnitType.HydrogenBomb,
  UnitType.MIRV,
] as const;

export const PLAYER_FEATURES = [
  "alive", "human", "nation", "tribe",
  "troops", "maxTroops", "troopFill", "troopGrowth",
  "gold", "landShare", "land",
  "troopsAttacking", "troopsAgainst",
  "traitor", "immune", "disconnected", "allies", "betrayals",
  ...STRUCTURES.map((u) => `levels:${u}`),
  "warships", "boats",
] as const;

export const RELATION_FEATURES = [
  "allied", "allianceTimeLeft", "wantsExtension",
  "requestedAlliance", "requestAge",
  "attacking", "attackTroops", "attackRetreating",
  "embargo", "targeting", "emoji", "emojiIndex",
  "border",
] as const;

export const CELL_FEATURES = [
  "land", "water", "shore", "highland", "mountain", "impassable",
  "fallout", "contested",
  ...STRUCTURES.map((u) => `levels:${u}`),
  "building", "warships", "boats", "tradeShips", "nukesIncoming",
] as const;

export const GLOBAL_FEATURES = [
  "time", "spawnPhase", "timeToLimit", "landToWin", "leaderShare",
  "humansAlive", "nationsAlive", "tribesAlive", "falloutShare",
  "spawnImmunity",
] as const;

/** Added per seat; the rest of a seat's view is its row and its masks. */
export const SEAT_FEATURES = [
  "alive", "canDelete", "canEmbargoAll", "boatsLeft", "readySilos",
  ...PRICED.map((u) => `price:${u}`),
  ...PRICED.map((u) => `affordable:${u}`),
] as const;

export interface WorldObservation {
  tick: number;
  cols: number;
  rows: number;
  players: Float32Array;
  numPlayers: number;
  pairs: Int32Array;
  relations: Float32Array;
  numRelations: number;
  cells: Float32Array;
  owners: Int32Array;
  shares: Float32Array;
  globals: Float32Array;
}

const index = <T extends readonly string[]>(names: T) =>
  Object.fromEntries(names.map((n, i) => [n, i])) as Record<T[number], number>;
const PF = index(PLAYER_FEATURES);
const RF = index(RELATION_FEATURES);
const CF = index(CELL_FEATURES);
const GF = index(GLOBAL_FEATURES);

const logScale = (v: number, top: number) => Math.log1p(Math.max(0, v)) / Math.log1p(top);
const TROOPS_TOP = 1e7;
const GOLD_TOP = 1e9;

/**
 * Encodes one game over its life. Holds the terrain, which is read once and
 * again only after a nuke turns land into water.
 */
export class Observer {
  private terrain: Float32Array | undefined;
  private terrainVersion = -1;

  constructor(private readonly game: Game) {}

  observe(grid: WorldGrid): WorldObservation {
    if (grid.game !== this.game) throw new Error("the grid is from another game");
    if (grid.tick !== this.game.ticks()) throw new Error("the grid is from another tick");
    const all = this.game.allPlayers();
    const numPlayers = all.reduce((m, p) => Math.max(m, p.smallID()), 0) + 1;
    const relations = this.relations(grid, numPlayers);
    const owners = new Int32Array(grid.cells * TOP_OWNERS);
    const shares = new Float32Array(grid.cells * TOP_OWNERS);
    const perCell = grid.samplesPerCell;
    for (let c = 0; c < grid.cells; c++) {
      const list = grid.holdings[c];
      for (let k = 0; k < Math.min(TOP_OWNERS, list.length); k++) {
        owners[c * TOP_OWNERS + k] = list[k].owner;
        shares[c * TOP_OWNERS + k] = list[k].count / perCell;
      }
    }
    return {
      tick: grid.tick,
      cols: grid.cols,
      rows: grid.rows,
      players: this.players(all, numPlayers),
      numPlayers,
      ...relations,
      cells: this.cells(grid),
      owners,
      shares,
      globals: this.globals(),
    };
  }

  private players(all: Player[], rows: number): Float32Array {
    const { game } = this;
    const F = PLAYER_FEATURES.length;
    const out = new Float32Array(rows * F);
    const land = game.numLandTiles();
    const config = game.config();
    for (const p of all) {
      const o = p.smallID() * F;
      out[o + PF[p.type() === PlayerType.Human ? "human" : p.type() === PlayerType.Nation ? "nation" : "tribe"]] = 1;
      if (!p.isAlive()) continue;
      const max = config.maxTroops(p);
      const sum = (attacks: { troops(): number }[]) => attacks.reduce((s, a) => s + a.troops(), 0);
      out[o + PF.alive] = 1;
      out[o + PF.troops] = logScale(p.troops(), TROOPS_TOP);
      out[o + PF.maxTroops] = logScale(max, TROOPS_TOP);
      out[o + PF.troopFill] = p.troops() / max;
      out[o + PF.troopGrowth] = (100 * config.troopIncreaseRate(p)) / max;
      out[o + PF.gold] = logScale(Number(p.gold()), GOLD_TOP);
      out[o + PF.landShare] = p.numTilesOwned() / land;
      out[o + PF.land] = logScale(p.numTilesOwned(), land);
      out[o + PF.troopsAttacking] = logScale(sum(p.outgoingAttacks()), TROOPS_TOP);
      out[o + PF.troopsAgainst] = logScale(sum(p.incomingAttacks()), TROOPS_TOP);
      out[o + PF.traitor] = p.isTraitor() ? 1 : 0;
      out[o + PF.immune] = p.isImmune() ? 1 : 0;
      out[o + PF.disconnected] = p.isDisconnected() ? 1 : 0;
      out[o + PF.allies] = logScale(p.alliances().length, 20);
      out[o + PF.betrayals] = logScale(p.betrayals(), 20);
      for (const u of p.units()) {
        const type = u.type();
        const s = (STRUCTURES as readonly UnitType[]).indexOf(type);
        if (s !== -1) out[o + PF[`levels:${STRUCTURES[s]}`]] += u.level();
        else if (type === UnitType.Warship) out[o + PF.warships]++;
        else if (type === UnitType.TransportShip) out[o + PF.boats]++;
      }
      for (const s of STRUCTURES) out[o + PF[`levels:${s}`]] = logScale(out[o + PF[`levels:${s}`]], 100);
      out[o + PF.warships] = logScale(out[o + PF.warships], 100);
      out[o + PF.boats] = logScale(out[o + PF.boats], 100);
    }
    return out;
  }

  private relations(grid: WorldGrid, rows: number) {
    const { game } = this;
    const F = RELATION_FEATURES.length;
    const now = game.ticks();
    const config = game.config();
    const edges = new Map<number, Float32Array>();
    const edge = (from: number, to: number): Float32Array => {
      const key = from * rows + to;
      let e = edges.get(key);
      if (e === undefined) edges.set(key, (e = new Float32Array(F)));
      return e;
    };

    for (const [key, length] of grid.borders) {
      const [a, b] = [Math.floor(key / 65536), key % 65536];
      edge(a, b)[RF.border] = edge(b, a)[RF.border] = logScale(length, 1000);
    }
    for (const p of game.players()) {
      const me = p.smallID();
      for (const a of p.alliances()) {
        const e = edge(me, a.other(p).smallID());
        e[RF.allied] = 1;
        e[RF.allianceTimeLeft] = (a.expiresAt() - now) / config.allianceDuration();
        e[RF.wantsExtension] = a.agreedToExtend(p) ? 1 : 0;
      }
      for (const r of p.outgoingAllianceRequests()) {
        const e = edge(me, r.recipient().smallID());
        e[RF.requestedAlliance] = 1;
        e[RF.requestAge] = (now - r.createdAt()) / config.allianceRequestDuration();
      }
      for (const a of p.outgoingAttacks()) {
        const e = edge(me, a.target().smallID());
        e[RF.attacking] = 1;
        e[RF.attackTroops] += a.troops();
        if (a.retreating()) e[RF.attackRetreating] = 1;
      }
      for (const m of p.getEmbargoes()) edge(me, m.target.smallID())[RF.embargo] = 1;
      for (const t of p.targets()) edge(me, t.smallID())[RF.targeting] = 1;
      for (const m of p.outgoingEmojis()) {
        // Row 0 stands for "everyone", as it does in the emoji action.
        const e = edge(me, m.recipientID === AllPlayers ? 0 : m.recipientID);
        e[RF.emoji] = 1;
        e[RF.emojiIndex] = (flattenedEmojiTable as readonly string[]).indexOf(m.message) / flattenedEmojiTable.length;
      }
    }

    // Sorted, so the encoding never depends on the order things happened.
    const keys = [...edges.keys()].sort((a, b) => a - b);
    const pairs = new Int32Array(keys.length * 2);
    const relations = new Float32Array(keys.length * F);
    keys.forEach((key, i) => {
      const e = edges.get(key)!;
      e[RF.attackTroops] = logScale(e[RF.attackTroops], TROOPS_TOP);
      pairs[i * 2] = Math.floor(key / rows);
      pairs[i * 2 + 1] = key % rows;
      relations.set(e, i * F);
    });
    return { pairs, relations, numRelations: keys.length };
  }

  private readTerrain(grid: WorldGrid): Float32Array {
    const map = this.game.map();
    const version = map.waterVersion();
    if (this.terrain !== undefined && version === this.terrainVersion) return this.terrain;
    const F = CELL_FEATURES.length;
    const out = new Float32Array(grid.cells * F);
    const w = map.width();
    const one = 1 / (CELL * CELL);
    for (let t = 0; t < w * map.height(); t++) {
      const o = grid.cellOf(t) * F;
      if (!map.isLand(t)) {
        out[o + CF.water] += one;
        continue;
      }
      out[o + CF.land] += one;
      if (map.isShore(t)) out[o + CF.shore] += one;
      const type = map.terrainType(t);
      if (type === TerrainType.Highland) out[o + CF.highland] += one;
      else if (type === TerrainType.Mountain) out[o + CF.mountain] += one;
      else if (type === TerrainType.Impassable) out[o + CF.impassable] += one;
    }
    this.terrain = out;
    this.terrainVersion = version;
    return out;
  }

  private cells(grid: WorldGrid): Float32Array {
    const F = CELL_FEATURES.length;
    const out = this.readTerrain(grid).slice();
    for (let c = 0; c < grid.cells; c++) {
      out[c * F + CF.fallout] = grid.fallout[c] / grid.samplesPerCell;
      out[c * F + CF.contested] = grid.edges[c] / grid.samplesPerCell;
    }
    for (const u of this.game.units()) {
      if (!u.isActive()) continue;
      const type = u.type();
      const o = grid.cellOf(u.tile()) * F;
      const s = (STRUCTURES as readonly UnitType[]).indexOf(type);
      if (s !== -1) {
        out[o + CF[`levels:${STRUCTURES[s]}`]] += u.level() / 10;
        if (u.isUnderConstruction()) out[o + CF.building] = 1;
      } else if (type === MOBILE[0]) out[o + CF.warships] += 0.2;
      else if (type === MOBILE[1]) out[o + CF.boats] += 0.2;
      else if (type === MOBILE[2]) out[o + CF.tradeShips] += 0.2;
      else if (NUKES.includes(type)) {
        const at = u.targetTile();
        if (at !== undefined) out[grid.cellOf(at) * F + CF.nukesIncoming] += 0.2;
      }
    }
    return out;
  }

  private globals(): Float32Array {
    const { game } = this;
    const out = new Float32Array(GLOBAL_FEATURES.length);
    const config = game.config();
    const seconds = game.elapsedGameSeconds();
    const limit = (config.gameConfig().maxTimerValue ?? 170) * 60;
    const land = game.numLandTiles();
    const open = Math.max(1, land - game.numTilesWithFallout());
    const alive = game.players();
    const count = (t: PlayerType) => alive.filter((p) => p.type() === t).length;
    out[GF.time] = seconds / 3600;
    out[GF.spawnPhase] = game.inSpawnPhase() ? 1 : 0;
    // Capped: an untimed game's hard stop is 170 minutes away and never matters.
    out[GF.timeToLimit] = Math.min(1, Math.max(0, limit - seconds) / 1800);
    out[GF.landToWin] = config.percentageTilesOwnedToWinTenths(seconds) / 1000;
    out[GF.leaderShare] = alive.reduce((m, p) => Math.max(m, p.numTilesOwned()), 0) / open;
    out[GF.humansAlive] = logScale(count(PlayerType.Human), 125);
    out[GF.nationsAlive] = logScale(count(PlayerType.Nation), 125);
    out[GF.tribesAlive] = logScale(count(PlayerType.Bot), 400);
    out[GF.falloutShare] = game.numTilesWithFallout() / land;
    out[GF.spawnImmunity] = game.isSpawnImmunityActive() ? 1 : 0;
    return out;
  }
}

/** One seat's private numbers. Zeros for a seat that is not in the game. */
export function observeSeat(game: Game, me: Player | null): Float32Array {
  const out = new Float32Array(SEAT_FEATURES.length);
  if (me === null || !me.isAlive()) return out;
  const gold = me.gold();
  const silos = me
    .units(UnitType.MissileSilo)
    .filter((s) => s.isActive() && !s.isInCooldown() && !s.isUnderConstruction());
  const max = Math.max(1, game.config().boatMaxNumber());
  const prices = PRICED.map((u) => game.unitInfo(u).cost(game, me));
  out.set([
    1,
    me.canDeleteUnit() ? 1 : 0,
    me.canEmbargoAll() ? 1 : 0,
    (max - me.unitCount(UnitType.TransportShip)) / max,
    logScale(silos.length, 20),
    ...prices.map((c) => logScale(Number(c), GOLD_TOP)),
    ...prices.map((c) => (gold >= c ? 1 : 0)),
  ]);
  return out;
}
