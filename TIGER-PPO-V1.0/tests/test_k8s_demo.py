import copy
import json
import tempfile
import unittest
from pathlib import Path

from tiger_ppo.k8s_demo import Workload, make_job, first_feasible, dispatch, load_workload


def job(name, slots, order):
    return make_job(Workload(name, slots, 1), order, "demo-test", "tiger-ppo-demo")


class FakeKubectl:
    """Simulate one complete job lifecycle per polling cycle."""
    def __init__(self, jobs):
        self.jobs = copy.deepcopy(jobs)
        self.released = []
        self.max_reserved = 0

    def all_jobs(self):
        active = [j for j in self.jobs if not j["spec"]["suspend"] and not j.get("status")]
        self.max_reserved = max(self.max_reserved, sum(int(j["metadata"]["annotations"]["tiger-ppo/slots"]) for j in active))
        if active and len(self.released) > 1:
            active[0]["status"] = {"conditions": [{"type":"Complete", "status":"True"}]}
        return copy.deepcopy(self.jobs)

    def release(self, name):
        j = next(j for j in self.jobs if j["metadata"]["name"] == name)
        j["spec"]["suspend"] = False
        self.released.append(name)


class AdmissionTests(unittest.TestCase):
    def test_prepared_jobs_are_suspended(self):
        doc = job("a", 2, 0)
        self.assertTrue(doc["spec"]["suspend"])
        self.assertNotIn("nodeName", doc["spec"]["template"]["spec"])
        self.assertNotIn("nvidia.com/gpu", doc["spec"]["template"]["spec"]["containers"][0]["resources"]["limits"])

    def test_first_feasible_and_pending_reservation(self):
        jobs = [job("a", 2, 0), job("b", 3, 1), job("c", 1, 2)]
        jobs[0]["spec"]["suspend"] = False
        # No status yet: admitted but still Pending, must reserve both slots.
        self.assertEqual(first_feasible(jobs, 4), ("demo-test-c", 2))
        jobs[0]["status"] = {"conditions": [{"type":"Complete", "status":"True"}]}
        self.assertEqual(first_feasible(jobs, 4), ("demo-test-b", 4))

    def test_policy_rejects_oversubscription(self):
        jobs = [job("a", 3, 0), job("b", 2, 1)]
        jobs[0]["spec"]["suspend"] = False
        client = FakeKubectl(jobs)
        with self.assertRaisesRegex(RuntimeError, "infeasible"):
            dispatch(client, "demo-test", 4, 2, 1, interval=0,
                     emit=lambda _: None, policy=lambda *_: ("demo-test-b", 1))

    def test_dispatch_loop(self):
        jobs = [job("a", 2, 0), job("b", 3, 1), job("c", 1, 2)]
        fake = FakeKubectl(jobs)
        events = []
        result = dispatch(fake, "demo-test", 4, 3, 2, interval=0, emit=events.append)
        self.assertEqual(result, 0)
        self.assertEqual(fake.released, ["demo-test-a", "demo-test-c", "demo-test-b"])
        self.assertLessEqual(fake.max_reserved, 4)
        self.assertEqual(json.loads(events[-1])["complete"], 3)

    def test_rejects_oversized_input(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "jobs.json"
            p.write_text(json.dumps([{"name":"a", "slots":5, "seconds":1}]))
            with self.assertRaises(ValueError):
                load_workload(p, 4)


if __name__ == "__main__":
    unittest.main()
