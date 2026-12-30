/**
 * Every intent a human client can send, as a typed choice with legality masks.
 *
 * A choice is a type, then whatever that type needs: a player, one of the
 * seat's own units or attacks, a map cell, an amount, a message. The masks ask
 * the engine's own validators (`canAttackPlayer`, `canSendAllianceRequest`,
 * `canBuild`, ...) wherever one exists. `env/test/actions.test.ts` checks both
 * directions in live games: a legal choice takes effect, and what a mask
 * refuses, the engine refuses too.
 *
 * Host and server intents (kick, pause, config, disconnect) are left out.
 */
import { AllPlayers, UnitType } from "@openfront/engine-api/game/GameTypes";
import {
  flattenedEmojiTable,
  Intent,
  QuickChatKeySchema,
} from "@openfront/engine-api/Schemas";
import { TileRef } from "@openfront/engine-api/game/GameMap";
import { getSpawnTiles } from "@openfront/engine/execution/Util";
import { Attack, Game, Player, Unit } from "@openfront/engine/game/Game";
import quickChatData from "resources/QuickChat.json";
import { WorldGrid } from "./WorldGrid";

/** What a type needs after it, in the order the policy picks them. */
type Arg = "player" | "own" | "cell" | "amount" | "emoji" | "chat";

export const ACTIONS = {
  noop: [],
  spawn: ["cell"],
  attack: ["player", "amount"],
  retreat: ["own"],
  boat: ["cell", "amount"],
  cancelBoat: ["own"],
  buildCity: ["cell"],
  buildDefensePost: ["cell"],
  buildSam: ["cell"],
  buildSilo: ["cell"],
  buildPort: ["cell"],
  buildFactory: ["cell"],
  buildWarship: ["cell"],
  atomBomb: ["cell"],
  hydrogenBomb: ["cell"],
  mirv: ["cell"],
  upgrade: ["own"],
  deleteUnit: ["own"],
  moveWarship: ["own", "cell"],
  allianceRequest: ["player"],
  allianceReject: ["player"],
  allianceExtend: ["player"],
  allianceBreak: ["player"],
  target: ["player"],
  embargoStart: ["player"],
  embargoStop: ["player"],
  embargoAllStart: [],
  embargoAllStop: [],
  emoji: ["player", "emoji"],
  quickChat: ["player", "chat"],
  donateGold: ["player", "amount"],
  donateTroops: ["player", "amount"],
} as const satisfies Record<string, readonly Arg[]>;

export type ActionType = keyof typeof ACTIONS;
export const ACTION_TYPES = Object.keys(ACTIONS) as ActionType[];

/** Shares of the seat's current troops (or gold). */
export const AMOUNTS = [0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1] as const;
export const EMOJIS = flattenedEmojiTable.length;
export const CHAT_KEYS: readonly string[] = QuickChatKeySchema.options;
/** Chat lines that name a third player ("attack [player]"). */
const CHAT_NEEDS_TARGET = new Set(
  Object.entries(quickChatData).flatMap(([category, lines]) =>
    lines.filter((l) => l.requiresPlayer).map((l) => `${category}.${l.key}`),
  ),
);

/** Emoji to the whole lobby. Row 0 is also unclaimed land for `attack`. */
export const EVERYONE = 0;

export interface Choice {
  type: ActionType;
  /** smallID; 0 is unclaimed land (attack) or everyone (emoji). */
  player?: number;
  /** Index into `ownTargets(type)`. */
  own?: number;
  cell?: number;
  /** Index into `AMOUNTS`. */
  amount?: number;
  emoji?: number;
  /** Index into `CHAT_KEYS`. */
  chat?: number;
}

const BUILDS: Partial<Record<ActionType, UnitType>> = {
  buildCity: UnitType.City,
  buildDefensePost: UnitType.DefensePost,
  buildSam: UnitType.SAMLauncher,
  buildSilo: UnitType.MissileSilo,
  buildPort: UnitType.Port,
  buildFactory: UnitType.Factory,
  buildWarship: UnitType.Warship,
  atomBomb: UnitType.AtomBomb,
  hydrogenBomb: UnitType.HydrogenBomb,
  mirv: UnitType.MIRV,
};

export function builtUnit(type: ActionType): UnitType | undefined {
  return BUILDS[type];
}

/** One seat's legal choices at one tick. Everything is computed on demand. */
export class SeatActions {
  private readonly game: Game;
  private readonly players = new Map<ActionType, Uint8Array>();
  private readonly owns = new Map<ActionType, (Unit | Attack)[]>();
  /** Cell -> the tile the choice decodes to, or -1. */
  private readonly tiles = new Map<string, Int32Array>();
  private neighbours: Set<number> | undefined;

  /** `me` is null until the engine has created the player. */
  constructor(
    private readonly grid: WorldGrid,
    private readonly me: Player | null,
  ) {
    this.game = grid.game;
  }

  /** 1 where the type has at least one legal completion. */
  typeMask(): Uint8Array {
    return Uint8Array.from(ACTION_TYPES, (t) => (this.typeLegal(t) ? 1 : 0));
  }

  typeLegal(type: ActionType): boolean {
    if (type === "noop") return true;
    const me = this.me;
    if (this.game.inSpawnPhase()) {
      return type === "spawn" && this.cellMask(type).includes(1);
    }
    if (type === "spawn" || me === null || !me.isAlive()) return false;
    switch (type) {
      case "embargoAllStart":
      case "embargoAllStop":
        return me.canEmbargoAll();
      case "moveWarship":
        // A warship floats on water, so its own cell is always a target.
        return this.ownTargets(type).length > 0;
    }
    // Every amount is a share of what the seat holds, so check the smallest.
    if ((type === "attack" || type === "boat" || type === "donateTroops") &&
        me.troops() * AMOUNTS[0] < 1) return false;
    if (type === "donateGold" && Number(me.gold()) * AMOUNTS[0] < 1) return false;
    const first = ACTIONS[type][0] as Arg;
    if (first === "player") return this.playerMask(type).includes(1);
    if (first === "own") return this.ownTargets(type).length > 0;
    return this.cellMask(type).includes(1);
  }

  /** Indexed by smallID. Length covers every player that ever existed. */
  playerMask(type: ActionType): Uint8Array {
    let mask = this.players.get(type);
    if (mask === undefined) {
      const all = this.game.allPlayers();
      const size = all.reduce((m, p) => Math.max(m, p.smallID()), 0) + 1;
      mask = new Uint8Array(size);
      const me = this.me;
      if (me !== null && me.isAlive() && !this.game.inSpawnPhase()) {
        if (type === "attack") mask[0] = this.borders().has(0) ? 1 : 0;
        if (type === "emoji") mask[0] = me.canSendEmoji(AllPlayers) ? 1 : 0;
        for (const p of this.game.players()) {
          if (p !== me && this.playerLegal(type, me, p)) mask[p.smallID()] = 1;
        }
      }
      this.players.set(type, mask);
    }
    return mask;
  }

  private playerLegal(type: ActionType, me: Player, p: Player): boolean {
    switch (type) {
      case "attack":
        return this.borders().has(p.smallID()) && me.canAttackPlayer(p);
      case "allianceRequest":
        return me.canSendAllianceRequest(p);
      case "allianceReject":
        return (
          !p.isFriendly(me) &&
          me.incomingAllianceRequests().some((r) => r.requestor() === p)
        );
      case "allianceExtend":
        // The engine takes an extension at any time. The client only offers
        // it near expiry, and this follows the client.
        return me.allianceInfo(p)?.canExtend ?? false;
      case "allianceBreak":
        return me.isAlliedWith(p);
      case "target":
        return me.canTarget(p);
      case "embargoStart":
        return !me.hasManualEmbargoAgainst(p);
      case "embargoStop":
        return me.hasEmbargoAgainst(p);
      case "emoji":
        return me.canSendEmoji(p);
      case "quickChat":
        return me.canSendQuickChat(p);
      case "donateGold":
        return me.canDonateGold(p);
      case "donateTroops":
        return (
          me.canDonateTroops(p) && this.game.config().maxTroops(p) - p.troops() >= 1
        );
      default:
        throw new Error(`${type} takes no player`);
    }
  }

  /** The seat's own units or attacks a type can act on, in a stable order. */
  ownTargets(type: ActionType): readonly (Unit | Attack)[] {
    let list = this.owns.get(type);
    if (list === undefined) {
      list = this.me === null || this.game.inSpawnPhase() ? [] : this.findOwn(type, this.me);
      this.owns.set(type, list);
    }
    return list;
  }

  private findOwn(type: ActionType, me: Player): (Unit | Attack)[] {
    switch (type) {
      case "retreat":
        return me.outgoingAttacks().filter((a) => a.isActive() && !a.retreating());
      case "cancelBoat":
        return me
          .units(UnitType.TransportShip)
          .filter((u) => u.isActive() && !u.transportShipState().isRetreating);
      case "upgrade":
        return me.units().filter((u) => me.canUpgradeUnit(u));
      case "deleteUnit":
        if (!me.canDeleteUnit()) return [];
        return me
          .units()
          .filter(
            (u) =>
              u.isActive() &&
              !u.isMarkedForDeletion() &&
              this.game.isLand(u.tile()) &&
              this.game.owner(u.tile()) === me,
          );
      case "moveWarship":
        return me.units(UnitType.Warship).filter((u) => u.isActive());
      default:
        throw new Error(`${type} takes none of the seat's own units`);
    }
  }

  /** 1 where the cell is a legal target. `own` is needed by moveWarship. */
  cellMask(type: ActionType, own?: number): Uint8Array {
    // A plain loop: Uint8Array.from with a callback took 0.5 ms per mask.
    const tiles = this.cellTiles(type, own);
    const mask = new Uint8Array(tiles.length);
    for (let i = 0; i < tiles.length; i++) mask[i] = tiles[i] === -1 ? 0 : 1;
    return mask;
  }

  private cellTiles(type: ActionType, own?: number): Int32Array {
    const key = `${type}/${own ?? ""}`;
    let out = this.tiles.get(key);
    if (out === undefined) {
      out = new Int32Array(this.grid.cells).fill(-1);
      this.findCells(type, own, out);
      this.tiles.set(key, out);
    }
    return out;
  }

  private findCells(type: ActionType, own: number | undefined, out: Int32Array): void {
    const { game, grid, me } = this;
    if (type === "spawn") {
      if (!game.inSpawnPhase()) return;
      if (game.config().isRandomSpawn() && me !== null && me.hasSpawned()) return;
      for (const cell of grid.cellsOf.get(0) ?? []) {
        const tile = grid.holding(cell, 0)!.any;
        if (getSpawnTiles(game.map(), tile).length > 0) out[cell] = tile;
      }
      return;
    }
    if (me === null || !me.isAlive() || game.inSpawnPhase()) return;

    if (type === "moveWarship") {
      const ship = this.ownTargets(type)[own ?? -1] as Unit | undefined;
      if (ship === undefined) throw new Error("moveWarship needs a warship first");
      for (let cell = 0; cell < grid.cells; cell++) {
        const t = grid.water[cell];
        if (t === -1) continue;
        const c = game.getWaterComponent(t);
        if (c !== null && game.hasWaterComponent(ship.tile(), c)) out[cell] = t;
      }
      out[grid.cellOf(ship.tile())] = ship.tile();
      return;
    }

    if (type === "boat") {
      this.findLandings(me, out);
      return;
    }

    const unit = BUILDS[type];
    if (unit === undefined) throw new Error(`${type} takes no cell`);
    if (game.config().isUnitDisabled(unit)) return;
    if (me.gold() < game.unitInfo(unit).cost(game, me)) return;

    switch (type) {
      case "buildWarship": {
        const ports = me
          .units(UnitType.Port)
          .filter((p) => p.isActive() && !p.isUnderConstruction());
        if (ports.length === 0) return;
        const reach = new Map<number, boolean>();
        for (let cell = 0; cell < grid.cells; cell++) {
          const t = grid.water[cell];
          const c = t === -1 ? null : game.getWaterComponent(t);
          if (c === null) continue;
          let ok = reach.get(c);
          if (ok === undefined) {
            ok = ports.some((p) => game.hasWaterComponent(p.tile(), c));
            reach.set(c, ok);
          }
          if (ok) out[cell] = t;
        }
        return;
      }
      case "atomBomb":
      case "hydrogenBomb":
      case "mirv": {
        // Whether a nuke can launch barely depends on where it is aimed, so
        // one engine check settles the seat and the rest is about the tile.
        let launch: boolean | undefined;
        for (let cell = 0; cell < grid.cells; cell++) {
          const tile = this.nukeTile(cell, type === "mirv");
          if (tile === -1) continue;
          launch ??= me.canBuild(unit, tile) !== false;
          if (!launch) return;
          out[cell] = tile;
        }
        return;
      }
      default:
        for (const cell of grid.cellsOf.get(me.smallID()) ?? []) {
          const mine = grid.holding(cell, me.smallID())!;
          out[cell] = type === "buildPort" ? mine.openShore : mine.open;
        }
    }
  }

  /** Aims at the largest rival in the cell, else whatever land or sea is there. */
  private nukeTile(cell: number, ownedOnly: boolean): TileRef {
    const list = this.grid.holdings[cell];
    const mine = this.me!.smallID();
    const rival = list.find((e) => e.owner !== 0 && e.owner !== mine);
    if (rival !== undefined) return rival.any;
    const owned = list.find((e) => e.owner !== 0);
    if (ownedOnly) return owned?.any ?? -1;
    return list[0]?.any ?? this.grid.water[cell];
  }

  private findLandings(me: Player, out: Int32Array): void {
    const { game, grid } = this;
    if (me.unitCount(UnitType.TransportShip) >= game.config().boatMaxNumber()) return;
    const coasts = new Set<number>();
    me.borderTiles().forEach((t) => {
      if (!game.isShore(t) || !game.isLand(t)) return;
      const c = game.getWaterComponent(t);
      if (c !== null) coasts.add(c);
    });
    if (coasts.size === 0) return;
    const attackable = new Map<number, boolean>();
    for (let cell = 0; cell < grid.cells; cell++) {
      for (const e of grid.holdings[cell]) {
        if (e.shore === -1 || e.owner === me.smallID()) continue;
        let ok = attackable.get(e.owner);
        if (ok === undefined) {
          const p = game.playerBySmallID(e.owner);
          ok = !p.isPlayer() || me.canAttackPlayer(p);
          attackable.set(e.owner, ok);
        }
        const c = ok ? game.getWaterComponent(e.shore) : null;
        if (c !== null && coasts.has(c)) {
          out[cell] = e.shore;
          break;
        }
      }
    }
  }

  /** smallIDs with land the seat's border touches; 0 is unclaimed land. */
  private borders(): Set<number> {
    if (this.neighbours === undefined) {
      const ids = new Set<number>();
      const map = this.game.map();
      const buf: TileRef[] = [0, 0, 0, 0];
      const mine = this.me!.smallID();
      this.me!.borderTiles().forEach((t) => {
        const n = map.neighbors4(t, buf);
        for (let i = 0; i < n; i++) {
          const o = map.ownerID(buf[i]);
          if (o !== mine && map.isLand(buf[i]) && !map.isImpassable(buf[i])) ids.add(o);
        }
      });
      this.neighbours = ids;
    }
    return this.neighbours;
  }

  /** The intent for a choice, or null for noop. Throws on a masked choice. */
  decode(choice: Choice): Intent | null {
    const { type } = choice;
    if (type === "noop") return null;
    if (!this.typeLegal(type)) throw new Error(`${type} is not legal now`);
    const args = ACTIONS[type] as readonly Arg[];
    const me = this.me;

    let playerID = "";
    if (args.includes("player")) {
      const id = choice.player ?? -1;
      if (this.playerMask(type)[id] !== 1) throw new Error(`${type}: player ${id} is masked`);
      const p = this.game.playerBySmallID(id);
      playerID = p.id() ?? "";
    }
    let own: Unit | Attack | undefined;
    if (args.includes("own")) {
      own = this.ownTargets(type)[choice.own ?? -1];
      if (own === undefined) throw new Error(`${type}: no own target ${choice.own}`);
    }
    let tile = -1;
    if (args.includes("cell")) {
      tile = this.cellTiles(type, choice.own)[choice.cell ?? -1] ?? -1;
      if (tile === -1) throw new Error(`${type}: cell ${choice.cell} is masked`);
    }
    const share = args.includes("amount") ? AMOUNTS[choice.amount ?? -1] : 0;
    if (share === undefined) throw new Error(`${type}: no amount ${choice.amount}`);

    const unit = BUILDS[type];
    if (unit !== undefined) return { type: "build_unit", unit, tile };
    switch (type) {
      case "spawn":
        return { type: "spawn", tile };
      case "attack":
        return {
          type: "attack",
          targetID: choice.player === 0 ? this.game.terraNullius().id() : playerID,
          troops: me!.troops() * share,
        };
      case "retreat":
        return { type: "cancel_attack", attackID: (own as Attack).id() };
      case "boat":
        return { type: "boat", troops: me!.troops() * share, dst: tile };
      case "cancelBoat":
        return { type: "cancel_boat", unitID: (own as Unit).id() };
      case "upgrade":
        return {
          type: "upgrade_structure",
          unit: (own as Unit).type(),
          unitId: (own as Unit).id(),
        };
      case "deleteUnit":
        return { type: "delete_unit", unitId: (own as Unit).id() };
      case "moveWarship":
        return { type: "move_warship", unitIds: [(own as Unit).id()], tile };
      case "allianceRequest":
        return { type: "allianceRequest", recipient: playerID };
      case "allianceReject":
        return { type: "allianceReject", requestor: playerID };
      case "allianceExtend":
        return { type: "allianceExtension", recipient: playerID };
      case "allianceBreak":
        return { type: "breakAlliance", recipient: playerID };
      case "target":
        return { type: "targetPlayer", target: playerID };
      case "embargoStart":
        return { type: "embargo", targetID: playerID, action: "start" };
      case "embargoStop":
        return { type: "embargo", targetID: playerID, action: "stop" };
      case "embargoAllStart":
        return { type: "embargo_all", action: "start" };
      case "embargoAllStop":
        return { type: "embargo_all", action: "stop" };
      case "emoji": {
        const emoji = choice.emoji ?? -1;
        if (!(emoji >= 0 && emoji < EMOJIS)) throw new Error(`no emoji ${emoji}`);
        const recipient = choice.player === EVERYONE ? AllPlayers : playerID;
        return { type: "emoji", recipient, emoji };
      }
      case "quickChat": {
        const key = CHAT_KEYS[choice.chat ?? -1];
        if (key === undefined) throw new Error(`no chat line ${choice.chat}`);
        // A line about a third player names the seat's current target, or
        // failing that the recipient.
        const about = me!.targets()[0]?.id() ?? playerID;
        return {
          type: "quick_chat",
          recipient: playerID,
          quickChatKey: key,
          ...(CHAT_NEEDS_TARGET.has(key) ? { target: about } : {}),
        };
      }
      case "donateGold":
        return {
          type: "donate_gold",
          recipient: playerID,
          gold: Math.floor(Number(me!.gold()) * share),
        };
      case "donateTroops":
        return { type: "donate_troops", recipient: playerID, troops: me!.troops() * share };
      default:
        throw new Error(`${type} has no intent`);
    }
  }
}
