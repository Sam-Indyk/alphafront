"""The learner against the real engine. Run: python -m unittest discover tests"""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from alphafront.actors import ActorPool, LobbyConfig
from alphafront.batch import Policy, compact, view
from alphafront.checkpoint import load_resumable, save_atomic
from alphafront.evaluate import play
from alphafront.league import League
from alphafront.net import FrontNet, NetConfig
from alphafront.rollout import Collector, RewardConfig
from alphafront.train import TrainConfig, Trainer, build

SMALL = NetConfig(dim=16, channels=8, depth=1)
LOBBY = LobbyConfig(minutes=1, tribes=5, seats=3, learners=3)


def everyone(tables):
    return [view(t, list(range(len(t.seats)))) for t in tables]


class Choices(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.kept = []
        for name in ("world", "africa"):
            with ActorPool(replace(LOBBY, map=name), 1, 2, 5) as pool:
                if not cls.kept:
                    cls.policy = Policy(FrontNet(pool.spec, SMALL).eval())
                    cls.spec = pool.spec
                for _ in range(40):
                    tables, _ = pool.observe()
                    out = cls.policy.act(everyone(tables))
                    cls.kept.append(out)
                    pool.act(out[0])
                pool.observe()          # the engine took the last choices too

    def test_choices_are_legal(self):
        types, args, seen = self.spec["types"], self.spec["args"], set()
        for choice, _, _, steps in self.kept:
            at = 0
            for s in steps:
                for i in range(len(s.seats["row"])):
                    c, uses = choice[at], args[types[choice[at][0]]]
                    seen.add(types[c[0]])
                    self.assertTrue(s.seats["type_mask"][i, c[0]])
                    if "player" in uses:
                        self.assertTrue(s.seats["player_mask"][i, c[1]])
                    if "own" in uses:
                        self.assertLess(c[2], s.seats["own_count"][i])
                    if "cell" in uses:
                        cells = np.unpackbits(s.seats["cell_mask"][i])[:s.rows * s.cols]
                        self.assertTrue(cells[c[3]])
                    at += 1
        self.assertGreater(len(seen), 10)

    def test_scoring_repeats_what_was_played(self):
        """Also when maps of two sizes share a batch and storage is halved."""
        first, last = self.kept[30], self.kept[70]
        self.assertNotEqual(first[3][0].cols, last[3][0].cols)
        with torch.no_grad():
            out = self.policy.score([compact(s) for s in first[3] + last[3]],
                                    np.concatenate([first[0], last[0]]))
        logp = np.concatenate([first[1], last[1]])
        value = np.concatenate([first[2], last[2]])
        np.testing.assert_allclose(out["logp"].numpy(), logp, atol=2e-3)
        np.testing.assert_allclose(
            self.policy.net.value.denormalise(out["value"]).numpy(), value, atol=2e-3)


class Rewards(unittest.TestCase):
    def test_returns_add_up_to_the_final_placement(self):
        """With no discount and lambda 1, every return is the final reward."""
        torch.manual_seed(1)
        rng = np.random.default_rng(1)
        with ActorPool(LOBBY, 1, 2, 11) as pool:
            net = FrontNet(pool.spec, SMALL)
            policy = Policy(net)
            league = League(net, "cpu", share=1.0)
            league.add(1)
            col = Collector(pool, policy, league, RewardConfig(gamma=1, lam=1), rng, 3)
            rivals = dict(col.rivals)
            roll = col.collect(70)
        self.assertGreater(len(roll.endings), 0)
        self.assertEqual({e["rival"] for e in roll.endings}, {1})
        self.assertEqual(rivals, {})
        self.assertEqual(roll.first[-1], len(roll))
        finals = {round(2 * e["score"] - 1, 4) for e in roll.endings}
        got = {round(float(r), 4) for r in roll.returns}
        self.assertLessEqual(finals, got)


class Saving(unittest.TestCase):
    def test_damaged_save_falls_back_and_never_starts_over(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "latest.pt"
            self.assertIsNone(load_resumable(path))
            save_atomic({"n": 1}, path)
            save_atomic({"n": 2}, path)
            path.write_bytes(path.read_bytes()[:50])
            self.assertEqual(load_resumable(path)["n"], 1)
            path.with_name("latest.pt.bak").write_bytes(b"")
            with self.assertRaises(RuntimeError):
                load_resumable(path)

    def test_run_resumes_with_the_same_weights(self):
        cfg = TrainConfig(lobby=LOBBY, net=SMALL, length=8, actors=1, games=2,
                          snapshot_every=1)
        with tempfile.TemporaryDirectory() as d:
            run = Trainer(cfg, Path(d), "cpu")
            try:
                before = [p.clone() for p in run.policy.net.parameters()]
                line = run.step()
                run.save()
                seeds = {t.key[2] for t in run.collector.tables}
            finally:
                run.close()
            weights = run.policy.net.state_dict()
            self.assertGreater(line["updates"], 0)
            self.assertTrue(any(not torch.equal(a, b) for a, b in
                                zip(before, run.policy.net.parameters())))
            again = Trainer(cfg, Path(d), "cpu")
            try:
                self.assertEqual(again.iteration, 1)
                self.assertEqual(list(again.league.members), [1])
                for k, v in again.policy.net.state_dict().items():
                    self.assertTrue(torch.equal(v, weights[k]), k)
                self.assertEqual(again.ppo.opt.state_dict()["state"][0]["step"],
                                 run.ppo.opt.state_dict()["state"][0]["step"])
                self.assertFalse(seeds & {t.key[2] for t in again.collector.tables})
                again.step()
            finally:
                again.close()

    def test_config_rejects_unknown_names(self):
        with self.assertRaises(ValueError):
            build(TrainConfig, {"ppo": {"learning_rate": 1}})


class Evaluation(unittest.TestCase):
    def test_every_game_ends_once(self):
        with ActorPool(LOBBY, 1, 1, 1) as pool:
            spec = pool.spec
        policy = Policy(FrontNet(spec, SMALL).eval())
        ends = play(policy, replace(LOBBY, learners=1, field="expander"), 5, 2, 50, at_once=2)
        self.assertEqual(sorted(e["seed"] for e in ends), list(range(50, 55)))


if __name__ == "__main__":
    unittest.main()
