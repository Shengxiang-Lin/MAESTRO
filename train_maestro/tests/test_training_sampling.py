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
