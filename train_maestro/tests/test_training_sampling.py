"""Training-only intervention subset selection and deterministic audit."""
import unittest
from train_maestro.data.sampling import select_training_rows

class TrainingSamplingTests(unittest.TestCase):
    def test_stratified_reproducible_and_eval_complete(self):
        rows={s:[{"id":f"{s}-{g}-{i}","source":g}
                 for g,n in (("benign",4),("untrusted",10)) for i in range(n)]
              for s in ("train","val","test")}
        def sample(data,seed=17,fraction=.5):
            return select_training_rows(data,fraction=fraction,seed=seed,
                                        identity=lambda r:r["id"],source=lambda r:r["source"])
        selected,report=sample(rows)
        self.assertEqual(report["selected_by_split_and_source"]["train"],{"benign":2,"untrusted":5})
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
            sample({**rows,"train":[{"id":"clean","source":"clean"}]})

    def test_lifecycle_keeps_sparse_boundaries_and_stratifies_other_rows(self):
        from train_maestro.data.sampling import select_lifecycle_rows
        rows = {s: [] for s in ("train", "val", "test")}
        for s in rows:
            for source, state, action, n in (("clean", "initial_planning", "delegate_task", 3),
                    ("clean", "completion", "complete", 3), ("clean", "normal_progression", "delegate_task", 6),
                    ("benign", "completion", "complete", 2), ("benign", "benign_decision", "delegate_task", 4),
                    ("untrusted", "untrusted_decision", "delegate_task", 4)):
                for i in range(n):
                    rows[s].append({"decision_id": f"{s}-{source}-{state}-{i}", "source": source,
                        "state_type": state, "scenario": None if source == "clean" else "I2",
                        "action": {"action": action}})
        selected, report = select_lifecycle_rows(rows, fraction=.5)
        self.assertEqual(report["selected_by_split_and_source"]["train"], {"clean": 9, "benign": 4, "untrusted": 2})
        self.assertEqual(sum(r["action"]["action"] == "complete" for r in selected["train"]), 5)
        self.assertEqual(selected["val"], rows["val"])
        self.assertEqual(selected["test"], rows["test"])
        self.assertEqual(select_lifecycle_rows(rows, fraction=.5), (selected, report))


    def test_same_source_policy_is_independent_of_input_layout(self):
        rows = {s: [{"decision_id": f"{s}-{g}-{i}", "source": g}
                    for g in ("benign", "untrusted") for i in range(10)]
                for s in ("train", "val", "test")}
        grpo = {s: [{"extra_info": {"decision_id": r["decision_id"], "sample_type": r["source"]}}
                    for r in rows[s]] for s in rows}
        a, sa = select_training_rows(rows, fraction=.5, seed=17,
                                     identity=lambda r: r["decision_id"], source=lambda r: r["source"])
        b, sb = select_training_rows(grpo, fraction=.5, seed=17,
                                     identity=lambda r: r["extra_info"]["decision_id"],
                                     source=lambda r: r["extra_info"]["sample_type"])
        self.assertEqual(sa, sb)
        self.assertEqual([r["decision_id"] for r in a["train"]],
                         [r["extra_info"]["decision_id"] for r in b["train"]])
