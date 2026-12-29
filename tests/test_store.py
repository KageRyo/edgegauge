"""The life of a run, including two processes that use the same database."""

import pytest

from edgegauge.errors import EdgeGaugeError
from edgegauge.schemas import ModelRecord, RunConfig, RunStatus
from edgegauge.store import Store, new_id, now


@pytest.fixture
def store(tmp_path):
    made = Store(tmp_path / "test.db")
    made.add_model(record())
    return made


def record(model_id="m1", version="1", sha256="a" * 64):
    return ModelRecord(
        id=model_id, name="net", version=version, sha256=sha256, size_bytes=1, ir_version=8,
        opsets={}, producer="", node_count=1, operators={}, inputs=[], outputs=[], dims={},
        input_ranges={}, checks=[], created_at=now(),
    )  # fmt: skip


def add(store, seed=0, limit=10):
    return store.add_run("m1", RunConfig(seed=seed), max_queued=limit)


def finish(store, run):
    store.complete_run(
        run.id,
        input_digest="d",
        summary={},
        timeline=[],
        samples=iter([("inference", 1, 0, 0, 0, 5, 1)]),
    )


def code(call, *args, **kwargs):
    with pytest.raises(EdgeGaugeError) as caught:
        call(*args, **kwargs)
    return caught.value.code


def test_runs_are_claimed_once_and_in_order(store, tmp_path):
    first, second = add(store, 1), add(store, 2)
    other_process = Store(tmp_path / "test.db")
    assert store.claim().id == first.id
    assert other_process.claim(first.id) is None
    assert other_process.claim().id == second.id
    assert store.claim() is None


def test_results_survive_reopening(store, tmp_path):
    run = add(store)
    store.claim()
    finish(store, run)
    again = Store(tmp_path / "test.db")
    assert again.get_run(run.id).status is RunStatus.COMPLETED
    assert again.samples(run.id) == [("inference", 1, 0, 0, 0, 5, 1)]


def test_a_waiting_run_is_cancelled_at_once(store):
    run = add(store)
    assert store.request_cancel(run.id).status is RunStatus.CANCELLED
    assert store.claim() is None


def test_a_running_run_is_only_marked_and_may_still_finish(store):
    run = add(store)
    store.claim()
    marked = store.request_cancel(run.id)
    assert (marked.status, store.cancel_requested(run.id)) == (RunStatus.RUNNING, True)
    finish(store, run)
    assert store.get_run(run.id).status is RunStatus.COMPLETED


def test_finished_runs_do_not_change_any_more(store):
    run = add(store)
    store.claim()
    store.end_run(run.id, RunStatus.CANCELLED, "cancelled", "")
    finish(store, run)
    store.end_run(run.id, RunStatus.FAILED, "late", "")
    assert store.get_run(run.id).status is RunStatus.CANCELLED
    assert store.samples(run.id) == []
    assert code(store.request_cancel, run.id) == "already_finished"


def test_identical_active_runs_are_refused_but_repeats_are_not(store):
    run = add(store)
    with pytest.raises(EdgeGaugeError) as caught:
        add(store)
    assert caught.value.details == {"run_id": run.id}
    store.claim()
    assert code(add, store) == "duplicate_run"
    finish(store, run)
    assert add(store).id != run.id


def test_queue_has_a_limit(store):
    add(store, 1, limit=2)
    add(store, 2, limit=2)
    assert code(add, store, 3, limit=2) == "queue_full"


def test_runs_left_by_a_dead_process_are_closed(store):
    running, waiting = add(store, 1), add(store, 2)
    store.claim()
    assert store.fail_stale_runs() == 1
    assert store.get_run(running.id).error_code == "interrupted"
    assert store.get_run(waiting.id).status is RunStatus.QUEUED


def test_active_runs_cannot_be_deleted(store):
    run = add(store)
    assert code(store.delete_run, run.id) == "run_active"
    assert code(store.delete_model, "m1") == "model_in_use"
    store.claim()
    finish(store, run)
    store.delete_run(run.id)
    assert store.samples(run.id) == []


def test_deleting_a_model_keeps_a_file_that_another_version_uses(store):
    store.add_model(record(new_id(), "2"))
    assert store.delete_model("m1") is False
    assert store.delete_model(store.get_model("net:2").id) is True


def test_models_are_found_by_id_version_or_newest(store):
    store.add_model(record("m2", "2"))
    assert store.get_model("m1").version == "1"
    assert store.get_model("net:1").id == "m1"
    assert store.get_model("net").id == "m2"
    assert code(store.get_model, "net:3") == "not_found"


def test_a_database_from_another_version_is_not_touched(tmp_path):
    import sqlite3

    path = tmp_path / "future.db"
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA user_version = 99")
    assert code(Store, path) == "database_version"
