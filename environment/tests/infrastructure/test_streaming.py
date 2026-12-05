"""Shared environment ordered streaming, durable checkpoint, and resume regressions."""
from __future__ import annotations

import hashlib
import json
import tempfile
import time
import unittest
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import patch

from environment.streaming import (
    OrderedJournal, StreamingError, output_lock, run_ordered,
    stable_signature, run_bounded,
)


class StreamingTests(unittest.TestCase):
    def test_independent_candidate_submission_is_bounded(self):
        submitted, completed = [], []

        class ControlledExecutor:
            def submit(self, worker, item):
                submitted.append(item)
                self.assert_window()
                future = Future()
                future.set_result(worker(item))
                return future

            def assert_window(self):
                if len(submitted) - len(completed) > 4:
                    raise AssertionError("too many outstanding candidates")

        run_bounded(
            ControlledExecutor(), lambda item: item * 2, range(25),
            max_pending=4,
            on_complete=lambda item, result: completed.append((item, result)),
        )
        self.assertEqual(submitted, list(range(25)))
        self.assertEqual(sorted(completed), [(i, 2 * i) for i in range(25)])
        with self.assertRaisesRegex(ValueError, "pending_limit"):
            run_bounded(ControlledExecutor(), lambda item: item, [],
                         max_pending=0)

    def test_bounded_candidate_failure_cancels_queued_work(self):
        futures = []

        class ControlledExecutor:
            def submit(self, worker, item):
                future = Future()
                futures.append(future)
                if item == 0:
                    future.set_exception(RuntimeError("worker failed"))
                return future

        with self.assertRaisesRegex(RuntimeError, "worker failed"):
            run_bounded(ControlledExecutor(), lambda item: item, range(25),
                         max_pending=4)
        self.assertEqual(len(futures), 4)
        self.assertTrue(all(future.cancelled() for future in futures[1:]))

    def test_shared_jsonl_reader_limit_and_strict_objects(self):
        from environment.persistence import read_jsonl
        from environment.task_construction.construction import read_jsonl as question_read
        from environment.data_export.source_io import read_jsonl as export_read
        from environment.trajectory_synthesis.main.generate_turns import read_jsonl as main_read
        from environment.trajectory_synthesis.subagent.naturalize import read_jsonl as subagent_read

        for reader in (question_read, export_read, main_read, subagent_read):
            self.assertIs(reader, read_jsonl)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "records.jsonl"
            with self.assertRaises(FileNotFoundError):
                read_jsonl(path)
            path.write_bytes('{"name":"证据"}\r\n\n{"count":2}\nnot-json\n'.encode())
            self.assertEqual(read_jsonl(path, limit=0), [])
            self.assertEqual(read_jsonl(path, limit=1), [{"name": "证据"}])
            self.assertEqual(read_jsonl(path, limit=2, progress=True),
                             [{"name": "证据"}, {"count": 2}])
            with self.assertRaisesRegex(ValueError, r":4: invalid_json"):
                read_jsonl(path)
            for bad in (True, -1, 1.5):
                with self.assertRaisesRegex(ValueError, "jsonl_limit"):
                    read_jsonl(path, limit=bad)
            for row in (b"null", b"[]", b"1", b'"text"'):
                path.write_bytes(b"\n" + row + b"\n")
                with self.assertRaisesRegex(ValueError, r":2: expected_json_object"):
                    read_jsonl(path)
            path.write_bytes(b'{}\n\xff\n')
            with self.assertRaisesRegex(ValueError, r":2: invalid_utf8"):
                read_jsonl(path)
            path.write_bytes(b"\n  \r\n")
            self.assertEqual(read_jsonl(path), [])
            path.write_bytes(b'{"last": true}')
            self.assertEqual(read_jsonl(path), [{"last": True}])

    def test_shared_publication_keeps_existing_byte_formats(self):
        from environment.persistence import (
            file_digest, write_json_atomic, write_jsonl_atomic,
        )
        from environment.streaming import file_digest as streaming_digest
        from environment.data_export.source_io import digest
        from environment.evidence_intervention.storage import _atomic_json, _atomic_jsonl

        value = {"name": "证据", "count": 2}
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            path = root / "nested" / "record.json"
            write_json_atomic(path, value)
            self.assertEqual(path.read_bytes(),
                             json.dumps(value, ensure_ascii=False, indent=2).encode())
            _atomic_json(path, value)
            self.assertEqual(path.read_bytes(),
                             (json.dumps(value, ensure_ascii=False,
                                         separators=(",", ":")) + "\n").encode())
            write_json_atomic(path, value, trailing_newline=True)
            self.assertEqual(path.read_bytes(),
                             (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())
            _atomic_jsonl(path, [value])
            expected = (json.dumps(value, ensure_ascii=False) + "\n").encode()
            self.assertEqual(path.read_bytes(), expected)
            self.assertEqual(file_digest(path), hashlib.sha256(expected).hexdigest())
            self.assertIs(streaming_digest, file_digest)
            self.assertIs(digest, file_digest)
            with self.assertRaises(TypeError):
                write_jsonl_atomic(path, [value, {"bad": object()}])
            self.assertEqual(path.read_bytes(), expected)
            write_jsonl_atomic(path, [])
            self.assertEqual(path.read_bytes(), b"")

    def test_generation_manifest_initialization_and_resume_fail_closed(self):
        from environment.persistence import ensure_generation_manifest

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            signature = {"source_code_sha256": {"module.py": "hash"}, "settings": {"seed": 1}}
            for source, compact in (("trusted_main", False), ("untrusted", True)):
                with self.subTest(source=source):
                    folder = root / source
                    ensure_generation_manifest(folder, signature, source=source,
                                               compact=compact, trailing_newline=compact)
                    manifest = folder / "manifest.json"
                    self.assertEqual(json.loads(manifest.read_text()), signature)
                    previous = manifest.read_bytes()
                    (folder / "journal.jsonl").write_text("{}\n")
                    ensure_generation_manifest(folder, signature, source=source)
                    self.assertEqual(manifest.read_bytes(), previous)
                    with self.assertRaisesRegex(ValueError, "signature_mismatch"):
                        ensure_generation_manifest(folder, {**signature, "settings": {"seed": 2}},
                                                   source=source)
                    self.assertEqual(manifest.read_bytes(), previous)
                    manifest.unlink()
                    with self.assertRaisesRegex(ValueError, "existing_output_without_manifest"):
                        ensure_generation_manifest(folder, signature, source=source)
                    self.assertFalse(manifest.exists())

    def test_subagent_clients_use_shared_transport_with_original_settings(self):
        from environment.trajectory_synthesis.subagent.naturalize import _clients

        with patch.dict("os.environ", {"MAESTRO_TEST_AUTHOR": "author-key",
                                      "MAESTRO_TEST_CRITIC": "critic-key"}):
            author, critic = _clients(
                api_base="http://author.invalid/v1", model="author",
                critic_api_base="http://critic.invalid/v1", critic_model="critic",
                api_key_env="MAESTRO_TEST_AUTHOR", critic_api_key_env="MAESTRO_TEST_CRITIC",
                timeout=17,
            )
        self.assertIsNot(author, critic)
        self.assertEqual((author.model, author.api_key, author.temperature,
                          author.max_tokens, author.timeout, author.top_p),
                         ("author", "author-key", 0.55, 1100, 17, None))
        self.assertEqual((critic.model, critic.api_key, critic.temperature,
                          critic.max_tokens, critic.timeout, critic.top_p),
                         ("critic", "critic-key", 0.0, 800, 17, None))

    def test_bounded_parallel_completion_writes_in_original_order(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            items = list(range(9))
            ids = [f"task-{i}" for i in items]
            calls = []
            committed = []

            def job(i):
                calls.append(i)
                if i == 0:
                    time.sleep(0.025)
                else:
                    time.sleep(0.002)
                return i

            def classify(i):
                return i % 3 != 0, {"value": i}, {"test": True}

            with output_lock(root, "test"):
                with OrderedJournal(root, "test", "sig", ids) as progress:
                    run_ordered(
                        items, job, classify, journal=progress, workers=3,
                        no_progress=True,
                        on_commit=lambda ix, ok, row, audit: committed.append(ix),
                    )
                    self.assertEqual(progress.completed, 9)
                    self.assertEqual(progress.accepted, 6)
                    self.assertEqual(progress.rejected, 3)
                    replay = progress.replay()
            self.assertEqual(committed, list(range(9)))
            self.assertEqual([row["value"] for _, row, _ in replay], items)
            self.assertEqual(set(calls), set(items))

    def test_interruption_resume_skips_committed_prefix(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ids = [f"scene-{i}" for i in range(6)]
            called = []
            def job(i):
                called.append(i)
                return i

            def halt(ix, ok, row, audit):
                if ix == 2:
                    raise RuntimeError("simulated interrupt after checkpoint")
            with output_lock(root, "resume"):
                with self.assertRaisesRegex(RuntimeError, "simulated interrupt"):
                    with OrderedJournal(
                        root, "resume", stable_signature({"case": 1}), ids,
                    ) as journal:
                        run_ordered(
                            list(range(6)), job,
                            lambda i: (True, {"value": i}, {}),
                            journal=journal, workers=1, no_progress=True,
                            on_commit=halt,
                        )
            # First three outcomes were durably checkpointed.
            called.clear()
            with output_lock(root, "resume"):
                with OrderedJournal(
                    root, "resume", stable_signature({"case": 1}), ids,
                ) as journal:
                    self.assertEqual(journal.completed, 3)
                    run_ordered(
                        list(range(6)), job,
                        lambda i: (True, {"value": i}, {}),
                        journal=journal, workers=2, no_progress=True,
                    )
                    self.assertEqual(journal.completed, 6)
                    self.assertEqual(
                        [row["value"] for _, row, _ in journal.replay()],
                        list(range(6)),
                    )
            self.assertEqual(set(called), {3, 4, 5})

    def test_checkpoint_truncates_uncommitted_tail(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with OrderedJournal(root, "recover", "stable", ["a", "b"]) as p:
                p.append(0, True, {"v": 1})
            target = root / "recover_accepted.jsonl"
            target.write_bytes(target.read_bytes() + b'{"uncommitted": true}\n')
            with OrderedJournal(root, "recover", "stable", ["a", "b"]) as p:
                self.assertEqual(p.completed, 1)
                self.assertEqual([row["v"] for _, row, _ in p.replay()], [1])
                p.append(1, False, {"v": 2})
            self.assertEqual(
                len((root / "recover_accepted.jsonl").read_text().splitlines()),
                1,
            )
            self.assertEqual(
                len((root / "recover_rejected.jsonl").read_text().splitlines()),
                1,
            )

    def test_changed_signature_or_tampering_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with OrderedJournal(root, "secure", "first", ["a"]) as p:
                p.append(0, True, {"answer": 3})
            with self.assertRaisesRegex(StreamingError, "signature"):
                OrderedJournal(root, "secure", "changed", ["a"])
            accepted = root / "secure_accepted.jsonl"
            accepted.write_bytes(accepted.read_bytes().replace(b'"answer": 3',
                                                               b'"answer": 4'))
            with self.assertRaisesRegex(StreamingError, "hash_mismatch"):
                OrderedJournal(root, "secure", "first", ["a"])

    def test_slow_first_item_bounds_all_uncommitted_results(self):
        # Deterministic executor: task zero finishes only when it is the sole
        # outstanding future. Every later task finishes immediately.
        first = Future()
        submissions = []
        before_first = []

        class ControlledExecutor:
            def __init__(self, max_workers):
                self.max_workers = max_workers

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def submit(self, job, item):
                submissions.append(item)
                if item == 0:
                    return first
                result = Future()
                result.set_result(job(item))
                return result

        def controlled_wait(futures, **kwargs):
            ready = {f for f in futures if f.done()}
            if not ready:
                before_first.extend(submissions)
                first.set_result(0)
                ready = {first}
            return ready, set(futures) - ready

        with tempfile.TemporaryDirectory() as td:
            with OrderedJournal(Path(td), "bounded", "sig",
                                [str(i) for i in range(12)]) as journal:
                with patch("environment.streaming.ThreadPoolExecutor", ControlledExecutor), \
                     patch("environment.streaming.wait", controlled_wait):
                    run_ordered(list(range(12)), lambda i: i,
                                lambda i: (True, {"value": i}, {}),
                                journal=journal, workers=2, no_progress=True)
                self.assertEqual(before_first, [0, 1, 2, 3])
                self.assertEqual(submissions, list(range(12)))
                self.assertEqual([row["value"] for _, row, _ in journal.replay()],
                                 list(range(12)))

    def test_resume_rejects_wrong_outcome_identity_before_append(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with OrderedJournal(root, "identity", "sig", ["a", "b"]) as journal:
                journal.append(0, True, {"value": 1})
            target = root / "identity_accepted.jsonl"
            data = target.read_bytes().replace(b'"task_id": "a"', b'"task_id": "b"')
            target.write_bytes(data)
            state_path = root / "identity_progress.json"
            state = json.loads(state_path.read_text())
            state["sha256"]["accepted"] = hashlib.sha256(data).hexdigest()
            state_path.write_text(json.dumps(state))
            with self.assertRaisesRegex(StreamingError, "outcome_does_not_match_audit"):
                OrderedJournal(root, "identity", "sig", ["a", "b"])

    def test_bad_serialization_does_not_leave_half_record(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with OrderedJournal(root, "atomic", "sig", ["a"]) as journal:
                with self.assertRaises(TypeError):
                    journal.append(0, True, {"value": 1}, {"bad": object()})
                self.assertEqual(journal.completed, 0)
                journal.append(0, True, {"value": 2})
                self.assertEqual(journal.replay(), [(True, {"value": 2}, {})])
            with OrderedJournal(root, "atomic", "sig", ["a"]) as journal:
                self.assertEqual(journal.replay(), [(True, {"value": 2}, {})])

    def test_checkpoint_rejects_noninteger_counts(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with OrderedJournal(root, "counts", "sig", ["a"]) as journal:
                journal.append(0, True, {"value": 1})
            target = root / "counts_progress.json"
            state = json.loads(target.read_text())
            for bad in (True, 1.0, "1", -1):
                with self.subTest(count=bad):
                    target.write_text(json.dumps(dict(state, accepted=bad)))
                    with self.assertRaisesRegex(StreamingError, "invalid_checkpoint_counts"):
                        OrderedJournal(root, "counts", "sig", ["a"])

    def test_directory_lock_and_double_writer(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with output_lock(root, "exclusive"):
                with self.assertRaisesRegex(StreamingError, "Another process"):
                    with output_lock(root, "exclusive"):
                        pass


if __name__ == "__main__":
    unittest.main()
