/**
 * The masks and the engine must describe the same set of actions.
 *
 *  - A choice the masks allow takes effect. Otherwise the policy wastes
 *    decisions on nothing and learns from rewards its action did not cause.
 *  - A target the masks refuse is refused by the engine too. Otherwise the
 *    agent has a move it can never find, and nothing crashes to say so.
 *
 * Both are checked in live games against what changed in the game, not
 * against the validators the masks are built from.
 */
import { AllPlayers, GameMapType, UnitType } from "@openfront/engine-api/game/GameTypes";
import { Attack, Player, Unit } from "@openfront/engine/game/Game";
import { Intent } from "@openfront/engine-api/Schemas";
import assert from "node:assert/strict";
import { before, test } from "node:test";
import { ACTION_TYPES, ACTIONS, ActionType, builtUnit, Choice, SeatActions } from "../src/actions";
import { FrontEnv, SeatAction } from "../src/FrontEnv";
import { createLobby, scriptedActions, seatRngs } from "../src/play";
import { publicFfa } from "../src/presets";
import { randomChoice } from "../src/randomPolicy";
import { Rng } from "../src/rng";
import { WorldGrid } from "../src/WorldGrid";

before(() => {
  console.debug = () => {};
  console.warn = () => {};
  console.log = () => {};
});

const SEATS = 8;

/** Rich and instant, so that late-game actions come up within a minute. */
function lobby(gameID: string, map: GameMapType) {
  return {
    gameID,
    seats: SEATS,
    config: {
      ...publicFfa(map, { compact: true, maxPlayers: SEATS }),
      infiniteGold: true,
      instantBuild: true,
      donateGold: true,
      donateTroops: true,
      bots: 40,
    },
  };
}

const forSeat = (env: FrontEnv, grid: WorldGrid, seat: number) =>
  new SeatActions(grid, env.seatPlayer(seat));

/**
 * Notes the state an action should change and returns a check of whether it
 * did. The check runs on every tick of the window and passes if any tick shows
 * the effect, since other players' moves can undo it a moment later.
 */
function watch(env: FrontEnv, me: Player, a: SeatActions, c: Choice): () => boolean {
  const game = env.game;
  const p = c.player ? (game.playerBySmallID(c.player) as Player) : null;
  const own = c.own === undefined ? undefined : a.ownTargets(c.type)[c.own];
  const unit = own as Unit;
  const built = builtUnit(c.type);
  if (built !== undefined) {
    const n = me.unitsConstructed(built);
    return () => me.unitsConstructed(built) > n;
  }
  switch (c.type) {
    case "attack": {
      const target = p ?? game.terraNullius();
      const old = new Set(me.outgoingAttacks().map((x) => x.id()));
      const opposing = me.incomingAttacks().some((x) => x.attacker() === target);
      return () =>
        opposing ||
        me.outgoingAttacks().some((x) => x.target() === target && !old.has(x.id()));
    }
    case "retreat":
      return () => (own as Attack).retreating() || !(own as Attack).isActive();
    case "boat": {
      const old = new Set(me.units(UnitType.TransportShip).map((u) => u.id()));
      return () => me.units(UnitType.TransportShip).some((u) => !old.has(u.id()));
    }
    case "cancelBoat":
      return () => !unit.isActive() || unit.transportShipState().isRetreating === true;
    case "upgrade": {
      const level = unit.level();
      return () => unit.level() > level;
    }
    case "deleteUnit":
      return () => unit.isMarkedForDeletion() || !unit.isActive();
    case "moveWarship": {
      const tile = (a.decode(c) as Extract<Intent, { type: "move_warship" }>).tile;
      return () => !unit.isActive() || unit.warshipState().patrolTile === tile;
    }
    case "allianceRequest":
      return () => !me.canSendAllianceRequest(p!);
    case "allianceReject":
      return () => !me.incomingAllianceRequests().some((r) => r.requestor() === p);
    case "allianceExtend": {
      const expires = me.allianceWith(p!)!.expiresAt();
      return () => {
        const now = me.allianceWith(p!);
        return now !== null && (now.agreedToExtend(me) || now.expiresAt() > expires);
      };
    }
    case "allianceBreak":
      return () => !me.isAlliedWith(p!);
    case "target":
      return () => me.targets().includes(p!);
    case "embargoStart":
      return () => me.hasManualEmbargoAgainst(p!);
    case "embargoStop":
      return () => !me.hasEmbargoAgainst(p!);
    case "embargoAllStart":
    case "embargoAllStop":
      return () => !me.canEmbargoAll();
    case "emoji": {
      const to = p === null ? AllPlayers : p.smallID();
      const since = game.ticks();
      return () =>
        me.outgoingEmojis().some((m) => m.recipientID === to && m.createdAt >= since);
    }
    case "quickChat":
      return () => !me.canSendQuickChat(p!);
    case "donateGold":
      return () => !me.canDonateGold(p!);
    case "donateTroops":
      return () => !me.canDonateTroops(p!);
    default:
      throw new Error(`no effect known for ${c.type}`);
  }
}

/** Intents act on the tick after they arrive, and nukes and ships one later. */
const WINDOW = 5;

function stepAndCheck(env: FrontEnv, actions: SeatAction[], checks: (() => boolean)[]): boolean[] {
  const seen = checks.map(() => false);
  for (let t = 0; t < WINDOW && !env.done; t++) {
    env.step(t === 0 ? actions : [], 1);
    checks.forEach((check, i) => (seen[i] ||= check()));
  }
  return seen;
}

for (const [gameID, map] of [
  ["AFactPang1", GameMapType.Pangaea],
  ["AFactWrld1", GameMapType.World],
] as const) {
  test(`legal choices take effect (${map})`, async () => {
    const env = await createLobby(lobby(gameID, map));
    const rngs = seatRngs(gameID, SEATS);
    const pick = Rng.fromString(`${gameID}/choice`);
    const tried = new Map<ActionType, number>();
    const failed: string[] = [];

    for (let d = 0; d < 260 && !env.done; d++) {
      // Scripts keep the seats alive and growing between checked decisions.
      if (d % 2 === 0) env.step(scriptedActions(env, rngs), 6);
      const grid = new WorldGrid(env.game);
      const actions: SeatAction[] = [];
      const checks: (() => boolean)[] = [];
      const labels: string[] = [];
      for (let seat = 0; seat < SEATS; seat++) {
        const me = env.seatPlayer(seat);
        if (me === null || !me.isAlive()) continue;
        const a = forSeat(env, grid, seat);
        const legal = ACTION_TYPES.filter((t) => t !== "noop" && a.typeLegal(t));
        // Least-tried first, so rare types are covered whenever they arise.
        const least = Math.min(...legal.map((t) => tried.get(t) ?? 0));
        const type = pick.pick(legal.filter((t) => (tried.get(t) ?? 0) <= least + 2));
        const c = randomChoice(a, type, pick);
        tried.set(type, (tried.get(type) ?? 0) + 1);
        actions.push({ seat, intent: a.decode(c)! });
        checks.push(watch(env, me, a, c));
        labels.push(`tick ${env.ticks} seat ${seat} ${JSON.stringify(c)}`);
      }
      stepAndCheck(env, actions, checks).forEach((ok, i) => {
        if (!ok) failed.push(labels[i]);
      });
    }
    const total = [...tried.values()].reduce((x, y) => x + y, 0);
    const counts = ACTION_TYPES.map((t) => `${t} ${tried.get(t) ?? 0}`).join(", ");
    const report = `${failed.length} of ${total} had no effect\n${counts}\n${failed.join("\n")}`;
    if (process.env.AF_VERBOSE) process.stderr.write(report + "\n");
    // Seats act at once, so a rival can take a tile or die within the same
    // tick. Those races are real in live games too. A wrong mask fails far
    // more often than this, and on one type.
    assert.ok(total > 1000, report);
    assert.ok(failed.length <= total * 0.01, report);
    for (const type of ACTION_TYPES) {
      const n = failed.filter((f) => f.includes(`"type":"${type}"`)).length;
      assert.ok(n <= Math.max(2, (tried.get(type) ?? 0) * 0.05), `${type}\n${report}`);
    }
  });
}

test("the engine refuses the players a mask refuses", async () => {
  const gameID = "AFactMask1";
  const env = await createLobby(lobby(gameID, GameMapType.Pangaea));
  const rngs = seatRngs(gameID, SEATS);
  const pick = Rng.fromString(gameID);
  // Only types where "the engine did something" is distinguishable from the
  // state the mask refused it for.
  const effect: Partial<Record<ActionType, (me: Player, p: Player) => () => boolean>> = {
    attack: (me, p) => {
      const old = new Set(me.outgoingAttacks().map((x) => x.id()));
      return () => me.outgoingAttacks().some((x) => x.target() === p && !old.has(x.id()));
    },
    allianceRequest: (me, p) => {
      const before = me.outgoingAllianceRequests().some((r) => r.recipient() === p);
      const allied = me.isAlliedWith(p);
      return () =>
        (!before && me.outgoingAllianceRequests().some((r) => r.recipient() === p)) ||
        (!allied && me.isAlliedWith(p));
    },
    target: (me, p) => {
      const before = me.targets().includes(p);
      return () => !before && me.targets().includes(p);
    },
  };
  let refused = 0;
  const wrong: string[] = [];
  for (let d = 0; d < 120 && !env.done; d++) {
    env.step(scriptedActions(env, rngs), 4);
    // One seat and one intent at a time: a second could cause the effect.
    const seat = d % SEATS;
    for (const type of Object.keys(effect) as ActionType[]) {
      const me = env.seatPlayer(seat);
      if (me === null || !me.isAlive()) continue;
      const mask = forSeat(env, new WorldGrid(env.game), seat).playerMask(type);
      const out = env.game.players().filter((p) => p !== me && mask[p.smallID()] === 0);
      if (out.length === 0) continue;
      const p = pick.pick(out);
      const intent: Intent =
        type === "attack"
          ? { type, targetID: p.id(), troops: me.troops() * 0.1 }
          : type === "target"
            ? { type: "targetPlayer", target: p.id() }
            : { type: "allianceRequest", recipient: p.id() };
      const happened = effect[type]!(me, p);
      const label = `tick ${env.ticks} ${type} on ${p.type()} ${p.smallID()}`;
      refused++;
      env.step([{ seat, intent }], 1);
      env.step([], 1);
      if (happened()) wrong.push(label);
    }
  }
  assert.ok(refused > 100, `only ${refused} refused targets were tried`);
  assert.deepEqual(wrong, []);
});

test("an alliance can be made, extended near expiry, and only then", async () => {
  // Nobody else on the map: idle seats would be conquered before the expiry.
  const base = lobby("AFactAlly1", GameMapType.Pangaea);
  const env = await createLobby({
    ...base,
    config: { ...base.config, bots: 0, nations: "disabled" },
  });
  const id = (seat: number) => env.seatPlayer(seat)!.smallID();
  const at = (seat: number) => forSeat(env, new WorldGrid(env.game), seat);
  const send = (seat: number, c: Choice) =>
    env.step([{ seat, intent: at(seat).decode(c)! }], 2);

  send(0, { type: "allianceRequest", player: id(1) });
  assert.equal(at(1).playerMask("allianceReject")[id(0)], 1);
  send(1, { type: "allianceRequest", player: id(0) });
  assert.ok(env.seatPlayer(0)!.isAlliedWith(env.seatPlayer(1)!));
  assert.equal(at(0).playerMask("attack")[id(1)], 0);
  assert.equal(at(0).typeLegal("allianceExtend"), false);

  const alliance = env.seatPlayer(0)!.allianceWith(env.seatPlayer(1)!)!;
  const expires = alliance.expiresAt();
  while (!at(0).typeLegal("allianceExtend")) {
    assert.ok(env.ticks < expires, "never offered an extension");
    env.step([], 20);
  }
  send(0, { type: "allianceExtend", player: id(1) });
  assert.equal(at(0).typeLegal("allianceExtend"), false);
  send(1, { type: "allianceExtend", player: id(0) });
  assert.ok(alliance.expiresAt() > expires);
});

test("a masked choice cannot be decoded, and spawning has its own mask", async () => {
  const opts = lobby("AFactSpwn1", GameMapType.Pangaea);
  const env = await FrontEnv.create(opts);
  env.step([], 1);
  const a = forSeat(env, new WorldGrid(env.game), 0);
  const legal = ACTION_TYPES.filter((t) => a.typeLegal(t));
  assert.deepEqual(legal, ["noop", "spawn"]);
  assert.throws(() => a.decode({ type: "attack", player: 0, amount: 0 }));

  const c = randomChoice(a, "spawn", new Rng(1));
  env.step([{ seat: 0, intent: a.decode(c)! }], 2);
  assert.ok(env.seatPlayer(0)!.hasSpawned());
  assert.throws(() => a.decode({ type: "spawn", cell: a.cellMask("spawn").indexOf(0) }));
});

test("every action type has an argument list and appears once", () => {
  assert.equal(new Set(ACTION_TYPES).size, Object.keys(ACTIONS).length);
});
