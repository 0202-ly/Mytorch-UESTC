"""Run: python -m unittest tests.test_autopilot -v"""
import inspect
import json
import tempfile
import unittest
from pathlib import Path

from autopilot.engine import decide, select_candidate, verify
from autopilot.flow import run_search, run_subagents
from autopilot.parse import parse_training_log
from autopilot.pocketflow import Flow, Node
from autopilot.protocols import run_protocol
from autopilot.schema import new_store
from autopilot.smoke_train import final_val_mse
from autopilot.tools import approve_confirmation, request_confirmation, training_command


ROOT = Path(__file__).absolute().parents[1]


def candidate(lr, batch_size=16, gemm="cupy", patience=0, **extra):
    config = {
        "lr": lr,
        "batch_size": batch_size,
        "gemm_backend": gemm,
        "patience": patience,
    }
    config.update(extra)
    return {"config": config, "source": "test"}


def scripted_store():
    return new_store(
        strategy="grid",
        budget_trials=3,
        seed=0,
        target=0.08,
        epochs_per_trial=2,
        candidates=[
            candidate(1e-3, 16),
            candidate(1e-4, 4),
            candidate(1e-2, 16),
        ],
    )


def digest(shared):
    history = []
    for record in shared["history"]:
        history.append({
            "run_id": record["run_id"],
            "decision": record["decision"],
            "inference": record["inference"],
            "config": record["config"],
            "metrics": record["metrics"],
            "verification": record["verification"],
            "checkpoint": record["checkpoint"],
            "rollback_target": record["rollback_target"],
            "unknowns": record["unknowns"],
            "command_display": record["command_display"],
        })
    return {
        "history": history,
        "best": shared["best"],
        "excluded": shared["excluded"],
        "rollback_target": shared["rollback_target"],
        "events": [(event["from"], event["type"], event["summary"]) for event in shared["events"]],
        "pending": shared["pending_confirmations"],
        "report": shared["report"],
    }


class PocketFlowTests(unittest.TestCase):
    def test_retry_then_fallback(self):
        class Always(Node):
            def __init__(self):
                super().__init__(max_retries=2)

            def exec(self, prep_res):
                raise RuntimeError("down")

            def exec_fallback(self, prep_res, exc):
                return "fallback"

            def post(self, shared, prep_res, exec_res):
                shared["value"] = exec_res
                return "default"

        shared = {}
        self.assertEqual(Always().run(shared), "default")
        self.assertEqual(shared["value"], "fallback")

    def test_node_attribute_does_not_survive_the_next_copy(self):
        class Counter(Node):
            def __init__(self):
                super().__init__()
                self.n = 0

            def exec(self, prep_res):
                self.n += 1
                return self.n

            def post(self, shared, prep_res, exec_res):
                shared["seen"].append(exec_res)
                shared["ticks"] += 1
                return "stop" if shared["ticks"] >= 2 else "default"

        counter = Counter()
        stop = Node()
        counter - "default" >> counter
        counter - "stop" >> stop
        shared = {"seen": [], "ticks": 0}
        Flow(counter).run(shared)
        self.assertEqual(shared["seen"], [1, 1])


class ParserTests(unittest.TestCase):
    def test_driving_log_line(self):
        text = (
            "Epoch 1/20\n"
            "  train MSE=0.123456; val MSE=0.234567, MAE=0.111111, "
            "zero-MSE=0.250000; train=1.23s, 100.0 samples/s; full_epoch=True\n"
        )
        parsed = parse_training_log(text)
        self.assertAlmostEqual(parsed["train_loss"], 0.123456)
        self.assertAlmostEqual(parsed["val_mse"], 0.234567)
        self.assertIsNone(parsed["accuracy"])

    def test_explicit_accuracy_line(self):
        parsed = parse_training_log("epoch 2 loss 0.20 accuracy 0.80 val_mse 0.11\n")
        self.assertEqual(parsed["accuracy"], 0.80)
        self.assertEqual(parsed["val_mse"], 0.11)


class DecisionTests(unittest.TestCase):
    def goal(self):
        return new_store(candidates=[])["goal"]

    def current(self, val_mse, **observation):
        base = {
            "log_present": True,
            "metrics_present": True,
            "checkpoint_present": True,
            "metrics_agree": True,
            "oom": False,
            "nan_token": False,
        }
        base.update(observation)
        return {
            "config_key": "k",
            "exit_code": 0 if observation.get("exit_code", 0) == 0 else observation["exit_code"],
            "metrics": {
                "val_mse": val_mse,
                "eval_split": "temporal_gap20",
                "metric": "val_mse",
                "seed": 0,
            },
            "observation": base,
        }

    def test_three_decisions(self):
        goal = self.goal()
        healthy = self.current(0.05)
        self.assertEqual(decide(healthy, goal, None, verify(healthy, goal, []))["decision"], "pass")
        later = self.current(0.20)
        best = {"metric": 0.05}
        self.assertEqual(decide(later, goal, best, verify(later, goal, []))["decision"], "early_stop")
        broken = self.current(None, nan_token=True, checkpoint_present=False)
        self.assertEqual(decide(broken, goal, best, verify(broken, goal, []))["decision"], "fail")

    def test_planner_does_not_mention_hardware(self):
        source = inspect.getsource(select_candidate)
        for word in ("cuda", "gpu", "oom", "显存"):
            self.assertNotIn(word, source.lower())


class LoopTests(unittest.TestCase):
    def setUp(self):
        root = ROOT / "tmp"
        root.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=str(root))
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_flow_matches_bare_loop(self):
        bare = json.loads(json.dumps(scripted_store()))
        flow = json.loads(json.dumps(scripted_store()))
        run_search(bare, self.root / "bare", runner="bare")
        run_search(flow, self.root / "flow", runner="flow")
        self.assertEqual(digest(bare), digest(flow))
        self.assertEqual([row["decision"] for row in flow["history"]], ["pass", "early_stop", "fail"])
        self.assertEqual(flow["rollback_target"], "r000")
        self.assertEqual(flow["history"][2]["rollback_target"], "r000")
        self.assertEqual(flow["checkpoint"], "r000/checkpoint.json")
        expected = final_val_mse(1e-3, 16, 2)
        self.assertAlmostEqual(flow["history"][0]["metrics"]["val_mse"], expected, places=5)
        self.assertTrue((self.root / "flow" / "r000" / "checkpoint.json").exists())
        self.assertFalse((self.root / "flow" / "r002" / "checkpoint.json").exists())

    def test_duplicate_config_is_not_trained_twice(self):
        shared = new_store(
            budget_trials=5,
            candidates=[candidate(1e-3), candidate(1e-3), candidate(3e-4)],
        )
        run_search(shared, self.root / "dedup")
        self.assertEqual([row["config"]["lr"] for row in shared["history"]], [1e-3, 3e-4])
        self.assertTrue(any(event["type"] == "dedup" for event in shared["events"]))

    def test_split_change_waits_for_a_person(self):
        shared = new_store(
            budget_trials=2,
            candidates=[
                candidate(1e-3, eval_split="random_frame"),
                candidate(1e-3),
            ],
        )
        run_search(shared, self.root / "confirm")
        self.assertEqual(len(shared["history"]), 1)
        self.assertEqual(shared["history"][0]["decision"], "pass")
        card = shared["pending_confirmations"][0]
        self.assertEqual(card["tool"], "change_split")
        self.assertEqual(card["status"], "pending")
        self.assertEqual(shared["goal"]["eval_split"], "temporal_gap20")
        approve_confirmation(shared, card["id"], self.root / "confirm")
        self.assertEqual(shared["goal"]["eval_split"], "random_frame")
        self.assertEqual(card["status"], "approved")

    def test_resume_continues_the_same_store(self):
        shared = new_store(
            strategy="grid",
            budget_trials=2,
            candidates=[candidate(1e-3), candidate(3e-4), candidate(1e-4), candidate(3e-3)],
        )
        run_search(shared, self.root / "resume")
        saved = json.loads((self.root / "resume" / "store.json").read_text(encoding="utf-8"))
        first = [row["run_id"] for row in saved["history"]]
        saved["goal"]["budget_trials"] = 4
        run_search(saved, self.root / "resume")
        self.assertEqual([row["run_id"] for row in saved["history"][:2]], first)
        self.assertEqual(len(saved["history"]), 4)

    def test_delete_checkpoint_is_not_executed_until_approved(self):
        workdir = self.root / "gate"
        workdir.mkdir()
        target = workdir / "r000"
        target.mkdir()
        checkpoint = target / "checkpoint.json"
        checkpoint.write_text("{}", encoding="utf-8")
        shared = new_store(candidates=[])
        shared["workdir"] = str(workdir)
        request_confirmation(
            shared,
            "delete_checkpoint",
            {"path": "r000/checkpoint.json"},
            "删除本轮检查点",
        )
        self.assertTrue(checkpoint.exists())
        approve_confirmation(shared, "c000", workdir)
        self.assertFalse(checkpoint.exists())
        self.assertEqual(shared["pending_confirmations"][0]["status"], "approved")
        outside = self.root / "secret.json"
        outside.write_text("{}", encoding="utf-8")
        request_confirmation(shared, "delete_data", {"path": "../secret.json"}, "试图删到运行目录之外")
        with self.assertRaises(ValueError):
            approve_confirmation(shared, "c001", workdir)
        self.assertTrue(outside.exists())

    def test_live_command_points_at_train_driving(self):
        goal = new_store(candidates=[], mode="live")["goal"]
        command = training_command(goal, candidate(1e-3)["config"], self.root / "live", 1)
        self.assertTrue(any(part.endswith("train_driving.py") for part in command))
        smoke = training_command(new_store(candidates=[])["goal"], candidate(1e-3)["config"], self.root / "live", 1)
        self.assertIn("autopilot.smoke_train", smoke)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        root = ROOT / "tmp"
        root.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=str(root))
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_measured_protocols_and_missing_transfer(self):
        gpu = run_protocol("gpu_monitor", ROOT)
        self.assertEqual(gpu["source"], "measured")
        self.assertGreater(gpu["gpu"]["samples"], 0)
        self.assertIn(gpu["judgment"] if "judgment" in gpu else gpu["gpu"]["judgment"], {"memory", "data", "compute", "unknown"})

        operator = run_protocol("operator_optimization", ROOT)
        self.assertGreaterEqual(len(operator["implementations"]), 3)
        self.assertEqual(operator["decision"], "pass")

        ps = run_protocol("ps_training", ROOT)
        self.assertGreaterEqual(len(ps["curve"]), 2)
        self.assertGreaterEqual(ps["curve"][-1]["accuracy"], ps["curve"][0]["accuracy"])

        benchmark = run_protocol("benchmark", ROOT)
        self.assertIsNotNone(benchmark["table"])
        self.assertEqual(benchmark["decision"], "pass")

        transfer = run_protocol("transfer_learning", ROOT)
        self.assertEqual(transfer["decision"], "fail")
        self.assertIn("transfer_evidence_missing", transfer["unknowns"])

    def test_protocol_flow_writes_a_report(self):
        shared = run_subagents(self.root / "protocols", repo=ROOT)
        self.assertEqual(len(shared["history"]), 5)
        self.assertIn("GPU 瓶颈", shared["report"])
        self.assertTrue((self.root / "protocols" / "report.md").exists())
        self.assertIn("transfer_evidence_missing", shared["unknowns"])


if __name__ == "__main__":
    unittest.main()
