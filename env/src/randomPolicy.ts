/** Uniform over legal types, then over legal targets: the floor any agent beats. */
import { ACTION_TYPES, ACTIONS, ActionType, AMOUNTS, CHAT_KEYS, Choice, EMOJIS, SeatActions } from "./actions";
import { Rng } from "./rng";

function pickSet(mask: Uint8Array, rng: Rng): number {
  const on: number[] = [];
  mask.forEach((v, i) => v === 1 && on.push(i));
  return rng.pick(on);
}

/** A legal completion of `type`, which must be legal itself. */
export function randomChoice(actions: SeatActions, type: ActionType, rng: Rng): Choice {
  const choice: Choice = { type };
  for (const arg of ACTIONS[type]) {
    if (arg === "player") choice.player = pickSet(actions.playerMask(type), rng);
    else if (arg === "own") choice.own = rng.int(actions.ownTargets(type).length);
    else if (arg === "cell") choice.cell = pickSet(actions.cellMask(type, choice.own), rng);
    else if (arg === "amount") choice.amount = rng.int(AMOUNTS.length);
    else if (arg === "emoji") choice.emoji = rng.int(EMOJIS);
    else choice.chat = rng.int(CHAT_KEYS.length);
  }
  return choice;
}

export function randomPolicy(actions: SeatActions, rng: Rng): Choice {
  const mask = actions.typeMask();
  return randomChoice(actions, rng.pick(ACTION_TYPES.filter((_, i) => mask[i] === 1)), rng);
}
