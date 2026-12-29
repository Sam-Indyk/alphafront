/**
 * Baseline players, by name: what an agent is measured against.
 *
 *   noop      spawns and never acts
 *   random    uniform over legal actions
 *   expander  the simple script that exercises the environment
 *   tuned     the strongest script here, set by hand. It outplays `expander` and
 *             loses to the engine's Impossible nations.
 *
 * The built-in nation AI is the other baseline. It is not a seat: a lobby asks
 * the engine for nations at a difficulty (see `evaluate.ts`).
 */
import { PlayerType, UnitType } from "@openfront/engine-api/game/GameTypes";
import { Intent } from "@openfront/engine-api/Schemas";
import { Player } from "@openfront/engine/game/Game";
import { ActionType, AMOUNTS, Choice, SeatActions } from "./actions";
import { FrontEnv } from "./FrontEnv";
import { randomPolicy } from "./randomPolicy";
import { Rng } from "./rng";
import { expanderPolicy } from "./scripted";
import { WorldGrid } from "./WorldGrid";

export interface SeatTurn {
  env: FrontEnv;
  seat: number;
  me: Player;
  /** Shared by every seat this decision, and built only if one asks. */
  grid: () => WorldGrid;
  rng: Rng;
}

/** Called once per decision for a living seat, after the spawn phase. */
export type Policy = (turn: SeatTurn) => Intent[];

export interface TunedParams {
  /** Troop fill kept at home when attacking a rival, and when taking a tribe or free land. */
  homeRival: number;
  homeTribe: number;
  homeWild: number;
  /** Share of troops per wave into unclaimed land. */
  wildShare: number;
  /** Troops sent, as a multiple of the target's own. More is cheaper per tile. */
  tribeEdge: number;
  rivalEdge: number;
  /** Troops answering an attack, as a multiple of the attackers. */
  answer: number;
  /** Most of our troops spent at once on answering an attack. */
  counter: number;
  /** Fill above which troops are being wasted, so the best target is hit anyway. */
  overflow: number;
  /** Neighbours with this many times our troops are asked for an alliance. */
  allyAbove: number;
  /** Chance per decision of asking, while the engine allows it. */
  askChance: number;
  /** Ports and factories wanted per city. */
  tradePerCity: number;
  /** Defence posts wanted per city once rivals border us. */
  postsPerCity: number;
}

export const TUNED: TunedParams = {
  homeRival: 0.2,
  homeTribe: 0.25,
  homeWild: 0.15,
  wildShare: 0.2,
  tribeEdge: 2,
  rivalEdge: 0.8,
  answer: 1,
  counter: 0.75,
  overflow: 0.8,
  allyAbove: 0,
  askChance: 1,
  tradePerCity: 0.4,
  postsPerCity: 0.2,
};

/** The largest offered share that sends no more than `share`, or the smallest. */
function amountFor(share: number): number {
  let best = 0;
  AMOUNTS.forEach((a, i) => a <= share + 1e-9 && (best = i));
  return best;
}

export function tunedPolicy(params: TunedParams): Policy {
  return ({ env, me, grid, rng }) => {
    const { game } = env;
    const a = new SeatActions(grid(), me);
    const out: Intent[] = [];
    const send = (c: Choice) => {
      const intent = a.decode(c);
      if (intent !== null) out.push(intent);
    };

    const neighbours = me.nearby().filter((n): n is Player => n.isPlayer());
    const rivals = neighbours.filter((n) => n.type() !== PlayerType.Bot);
    const troops = me.troops();
    const fill = troops / game.config().maxTroops(me);

    // Diplomacy: accept anyone we are not about to beat, ask the strong, and
    // renew what is running out.
    const requests = a.playerMask("allianceRequest");
    const extensions = a.playerMask("allianceExtend");
    for (const r of me.incomingAllianceRequests()) {
      const from = r.requestor();
      const useful = from.troops() > params.allyAbove * troops;
      if (useful && requests[from.smallID()]) send({ type: "allianceRequest", player: from.smallID() });
    }
    for (const n of rivals) {
      const id = n.smallID();
      if (extensions[id] && n.troops() > params.allyAbove * troops) {
        send({ type: "allianceExtend", player: id });
      }
      if (requests[id] && n.troops() > params.allyAbove * troops && rng.chance(params.askChance)) {
        send({ type: "allianceRequest", player: id });
      }
    }

    // War: one new attack per decision.
    const attackable = a.playerMask("attack");
    const max = game.config().maxTroops(me);
    const busy = new Set(me.outgoingAttacks().map((x) => x.target().smallID()));
    const incoming = me.incomingAttacks().filter((x) => !x.retreating());
    const strike = (player: number, amount: number) =>
      send({ type: "attack", player, amount: amountFor(amount / troops) });
    const can = (p: Player) => attackable[p.smallID()] === 1 && !busy.has(p.smallID());
    // Troops per tile is what an attacker pays for land, and what it wins back.
    const density = (p: Player) => p.troops() / Math.max(1, p.numTilesOwned());
    const thinnest = (ps: Player[]) =>
      ps.reduce<Player | null>((b, p) => (b === null || density(p) < density(b) ? p : b), null);
    const spare = (home: number) => troops - home * max;

    // An attack on someone attacking us cancels their troops one for one,
    // before they take any land. It is the cheapest defence there is.
    const threat = incoming
      .filter((x) => attackable[x.attacker().smallID()] === 1)
      .sort((x, y) => y.troops() - x.troops())[0];
    if (!a.typeLegal("attack")) {
      // Too few troops to send any.
    } else if (threat !== undefined && threat.troops() > 0.05 * troops && fill > 0.1) {
      strike(threat.attacker().smallID(), Math.min(threat.troops() * params.answer, params.counter * troops));
    } else if (attackable[0] && !busy.has(0) && spare(params.homeWild) > 0) {
      strike(0, params.wildShare * troops);
    } else {
      const tribe = thinnest(
        neighbours.filter(
          (p) =>
            p.type() === PlayerType.Bot &&
            can(p) &&
            params.tribeEdge * p.troops() < spare(params.homeTribe),
        ),
      );
      // Someone already fighting has fewer troops to spare against us.
      const edge = (p: Player) => params.rivalEdge * (p.incomingAttacks().length > 0 ? 0.8 : 1);
      const prey = thinnest(
        rivals.filter((p) => can(p) && edge(p) * p.troops() < spare(params.homeRival)),
      );
      const full = fill > params.overflow ? thinnest(rivals.filter(can)) : null;
      if (tribe !== null) strike(tribe.smallID(), Math.max(0.1 * troops, params.tribeEdge * tribe.troops()));
      else if (prey !== null) strike(prey.smallID(), spare(params.homeRival));
      else if (full !== null) strike(full.smallID(), spare(0.5));
      else if (neighbours.every((p) => !can(p)) && fill > 0.5 && a.typeLegal("boat")) {
        // Nobody to fight on land: go overseas, nearest coast first.
        const mask = a.cellMask("boat");
        const { cols } = grid();
        const home = grid().cellOf(me.spawnTile() ?? 0);
        let best = -1;
        let bestDist = Infinity;
        mask.forEach((ok, c) => {
          if (!ok) return;
          const d = Math.abs((c % cols) - (home % cols)) +
            Math.abs(Math.floor(c / cols) - Math.floor(home / cols));
          if (d < bestDist) [best, bestDist] = [c, d];
        });
        if (best !== -1) send({ type: "boat", cell: best, amount: amountFor(0.2) });
      }
    }

    // Economy: cities raise the troop cap, trade pays for the rest.
    const count = (u: UnitType) => me.unitsOwned(u);
    const cities = count(UnitType.City);
    const wants: [ActionType, UnitType, boolean][] = [
      ["buildPort", UnitType.Port, cities > 0 && count(UnitType.Port) < params.tradePerCity * cities],
      ["buildFactory", UnitType.Factory, cities > 1 && count(UnitType.Factory) < params.tradePerCity * cities],
      ["buildDefensePost", UnitType.DefensePost, rivals.length > 0 && count(UnitType.DefensePost) < params.postsPerCity * cities],
      ["buildCity", UnitType.City, true],
    ];
    for (const [type, , wanted] of wants) {
      if (!wanted || !a.typeLegal(type)) continue;
      const cells: number[] = [];
      a.cellMask(type).forEach((ok, c) => ok && cells.push(c));
      send({ type, cell: rng.pick(cells) });
      break;
    }
    return out;
  };
}

export const POLICIES: Record<string, Policy> = {
  noop: () => [],
  random: ({ me, grid, rng }) => {
    const a = new SeatActions(grid(), me);
    const intent = a.decode(randomPolicy(a, rng));
    return intent === null ? [] : [intent];
  },
  expander: ({ env, seat, rng }) => expanderPolicy(env, seat, rng),
  tuned: tunedPolicy(TUNED),
};
