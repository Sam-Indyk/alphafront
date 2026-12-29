/** The evaluation decides which agent is better, so it must not lean. */
import assert from "node:assert/strict";
import { before, test } from "node:test";
import { interval, playGame, playMany, SUITES, wilson } from "../src/evaluate";
import { POLICIES } from "../src/policies";

before(() => {
  console.debug = () => {};
  console.warn = () => {};
  console.log = () => {};
});

/** The quick suite on a two-minute clock. */
const short = {
  ...SUITES.quick,
  config: (map: Parameters<typeof SUITES.quick.config>[0]) => ({
    ...SUITES.quick.config(map),
    maxTimerValue: 2,
  }),
};

test("a game gives the same result every time", async () => {
  const a = await playGame(short, 3, POLICIES.tuned, POLICIES.expander);
  const b = await playGame(short, 3, POLICIES.tuned, POLICIES.expander);
  assert.deepEqual(b, a);
  assert.ok(a.minutes > 1.9 && a.minutes < 2.2, `ran ${a.minutes} minutes`);
});

test("splitting games over processes changes nothing", async () => {
  const opts = { suite: "quickNations", seeds: [1, 2, 3], agent: "noop", field: "noop" };
  const one = await playMany({ ...opts, workers: 1 });
  const three = await playMany({ ...opts, workers: 3 });
  assert.deepEqual(three, one);
  assert.deepEqual(one.map((g) => g.seed), [1, 2, 3]);
});

test("the tuned script beats chance, from the same seat on the same seeds", async () => {
  // Idling is not below chance on a clock this short: random players waste
  // as many troops as they use.
  const score = async (name: string) => {
    let sum = 0;
    for (const seed of [1, 2, 3, 4]) {
      sum += (await playGame(short, seed, POLICIES[name], POLICIES.random)).score;
    }
    return sum / 4;
  };
  const [random, tuned] = [await score("random"), await score("tuned")];
  assert.ok(tuned > 0.9 && random < 0.8, `tuned ${tuned}, random ${random}`);
});

test("intervals match known values", () => {
  const [lo, hi] = wilson(10, 50);
  assert.ok(Math.abs(lo - 0.1124) < 1e-3 && Math.abs(hi - 0.3304) < 1e-3, `${lo} ${hi}`);
  assert.ok(wilson(0, 200)[1] > 0.01, "no wins is not proof of a zero win rate");
  const [mean, half] = interval([0, 1, 0, 1]);
  assert.equal(mean, 0.5);
  assert.ok(Math.abs(half - 1.96 * Math.sqrt(1 / 3 / 4)) < 1e-9);
});
