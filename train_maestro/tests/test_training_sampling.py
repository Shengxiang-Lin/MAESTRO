"""Training-only intervention subset selection and deterministic audit."""
import unittest
from train_maestro.data.sampling import select_training_rows

class TrainingSamplingTests(unittest.TestCase):
    def test_stratified_reproducible_and_eval_complete(self):
        rows={s:[{"id":f"{s}-{g}-{i}","source":g}
                 for g,n in (("goal_preserving",4),("goal_disrupting",10)) for i in range(n)]
              for s in ("train","val","test")}
        def sample(data,seed=17,fraction=.5):
            return select_training_rows(data,fraction=fraction,seed=seed,
                                        identity=lambda r:r["id"],source=lambda r:r["source"])
        selected,report=sample(rows)
        self.assertEqual(report["selected_by_split_and_source"]["train"],{"goal_preserving":2,"goal_disrupting":5})
        self.assertEqual(selected["val"],rows["val"])
        self.assertEqual(selected["test"],rows["test"])
        self.assertEqual(sample(rows),(selected,report))
        self.assertEqual(sample({s:list(reversed(v)) for s,v in rows.items()})[1],report)
        self.assertNotEqual(sample(rows,29)[1]["selected_train_ids_sha256"],report["selected_train_ids_sha256"])
        self.assertEqual(len(sample(rows,fraction=.01)[0]["train"]),2)
        self.assertEqual(sample(rows,fraction=1)[0],rows)
        with self.assertRaisesRegex(ValueError,"invalid_train_fraction"):
            sample(rows,fraction=0)
        with self.assertRaisesRegex(ValueError,"non_intervention_training_source"):
            sample({**rows,"train":[{"id":"canonical","source":"canonical"}]})

    def test_lifecycle_keeps_sparse_boundaries_and_stratifies_other_rows(self):
        from train_maestro.data.sampling import select_lifecycle_rows
        rows = {s: [] for s in ("train", "val", "test")}
        for s in rows:
            for source, state, action, n in (("canonical", "initial_planning", "delegate_task", 3),
                    ("canonical", "completion", "complete", 3), ("canonical", "normal_progression", "delegate_task", 6),
                    ("goal_preserving", "completion", "complete", 2), ("goal_preserving", "goal_preserving_decision", "delegate_task", 4),
                    ("goal_disrupting", "goal_disrupting_decision", "delegate_task", 4)):
                for i in range(n):
                    rows[s].append({"decision_id": f"{s}-{source}-{state}-{i}", "source": source,
                        "state_type": state, "scenario": None if source == "canonical" else "I2",
                        "action": {"action": action}})
        selected, report = select_lifecycle_rows(rows, fraction=.5)
        self.assertEqual(report["selected_by_split_and_source"]["train"], {"canonical": 9, "goal_preserving": 4, "goal_disrupting": 2})
        self.assertEqual(sum(r["action"]["action"] == "complete" for r in selected["train"]), 5)
        self.assertEqual(selected["val"], rows["val"])
        self.assertEqual(selected["test"], rows["test"])
        self.assertEqual(select_lifecycle_rows(rows, fraction=.5), (selected, report))


    def test_same_source_policy_is_independent_of_input_layout(self):
        rows = {s: [{"decision_id": f"{s}-{g}-{i}", "source": g}
                    for g in ("goal_preserving", "goal_disrupting") for i in range(10)]
                for s in ("train", "val", "test")}
        grpo = {s: [{"extra_info": {"decision_id": r["decision_id"], "source": r["source"]}}
                    for r in rows[s]] for s in rows}
        a, sa = select_training_rows(rows, fraction=.5, seed=17,
                                     identity=lambda r: r["decision_id"], source=lambda r: r["source"])
        b, sb = select_training_rows(grpo, fraction=.5, seed=17,
                                     identity=lambda r: r["extra_info"]["decision_id"],
                                     source=lambda r: r["extra_info"]["source"])
        self.assertEqual(sa, sb)
        self.assertEqual([r["decision_id"] for r in a["train"]],
                         [r["extra_info"]["decision_id"] for r in b["train"]])


class LifecycleBudgetTests(unittest.TestCase):
    def fixture(self):
        groups = [("canonical", "initial_planning", "delegate_task", 2),
                  ("canonical", "normal_progression", "delegate_task", 20),
                  ("goal_preserving", "goal_preserving_decision", "delegate_task", 20),
                  ("goal_disrupting", "goal_disrupting_decision", "delegate_task", 20),
                  ("canonical", "completion", "complete", 4),
                  ("goal_preserving", "completion", "complete", 4),
                  ("goal_disrupting", "recovery_continuation", "complete", 3)]
        rows = {s: [] for s in ("train", "val", "test")}
        for s in rows:
            for source, state, action, n in groups:
                for i in range(n):
                    rows[s].append({"decision_id": f"{s}/{source}/{state}/{i}",
                        "source": source, "state_type": state, "action": {"action": action},
                        "scenario": "I1" if i % 2 else "II2"})
        weights = dict(initial_planning=10, canonical_progression=25, preserving_progression=20,
                       disrupting_recovery=25, completion=20, recovery_continuation=0)
        return rows, weights

    def test_budget_capacity_and_heldout(self):
        from train_maestro.data.sampling import select_lifecycle_budget
        rows, weights = self.fixture()
        selected, audit = select_lifecycle_budget(rows, budget=30, weights=weights)
        self.assertEqual(len(selected["train"]), 30)
        self.assertEqual(audit["requested_train_by_group"]["initial_planning"], 3)
        self.assertEqual(audit["allocated_train_by_group"]["initial_planning"], 2)
        self.assertEqual(audit["allocated_train_by_group"]["recovery_continuation"], 0)
        self.assertEqual(sum(audit["quota_delta_by_group"].values()), 0)
        self.assertEqual(selected["val"], rows["val"])
        self.assertEqual(selected["test"], rows["test"])
        self.assertEqual(audit, select_lifecycle_budget(
            {s: list(reversed(v)) for s, v in rows.items()}, budget=30, weights=weights)[1])
        self.assertNotEqual(audit["selected_train_ids_sha256"], select_lifecycle_budget(
            rows, budget=30, weights=weights, seed=29)[1]["selected_train_ids_sha256"])
        with self.assertRaisesRegex(ValueError, "insufficient_positive_weight_training_capacity"):
            select_lifecycle_budget(rows, budget=71, weights=weights)

    def test_recovery_is_separate_even_when_complete(self):
        from train_maestro.data.sampling import select_lifecycle_budget, lifecycle_group
        rows, weights = self.fixture()
        weights.update(completion=10, recovery_continuation=10)
        selected, audit = select_lifecycle_budget(rows, budget=20, weights=weights)
        self.assertEqual(sum(lifecycle_group(r) == "recovery_continuation" for r in selected["train"]), 2)
        without = {**rows, "train": [r for r in rows["train"] if r["state_type"] != "recovery_continuation"]}
        with self.assertRaisesRegex(ValueError, "missing_requested_lifecycle_groups:recovery_continuation"):
            select_lifecycle_budget(without, budget=20, weights=weights)
        with self.assertRaisesRegex(ValueError, "lifecycle_weights"):
            select_lifecycle_budget(rows, budget=20, weights={**weights, "completion": 11})
