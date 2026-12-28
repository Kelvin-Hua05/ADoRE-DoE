import copy
import json
import warnings

import numpy as np
import pytest

import adore_doe as ad
from adore_doe.pipeline import (DataError, RunDirectory, RunError, environment_info, parse_config, proposed_table,
                                read_design_csv, read_filled_runs, read_measured_csv, write_table)
from adore_doe.pipeline.environment import environment_differences

pytest.importorskip("yaml")                                    # the run directory stores a YAML snapshot

FACTORS = [ad.Factor("Width", 20, 40, unit="nm"), ad.Factor("Spacing", 10, 25)]
RESPONSES = ["C", "R"]
CODED = np.array([[0.0, 0.0], [1.0, -1.0], [-1.0 / 3.0, 0.5]])
RAW = {"version": 1, "project": {"name": "demo", "seed": 11},
       "factors": [{"name": "Width", "low": 20, "high": 40, "unit": "nm"}, {"name": "Spacing", "low": 10, "high": 25}],
       "responses": [{"name": "C"}, {"name": "R"}], "design": {"runs": 8}, "active_learning": {"stopping": {"n_max": 20}}}


def config(tmp_path, **project):
    raw = copy.deepcopy(RAW)
    raw["project"].update(project)
    return parse_config(raw, base_dir=tmp_path)


def filled(tmp_path, values=("1.5", "2.5", "3.5")):
    table = proposed_table(FACTORS, RESPONSES, CODED, round_no=1, point_type="active_learning", source="AL-iter-1")
    write_table(tmp_path / "proposed.csv", table)
    done = table.copy()
    done["C"], done["R"] = list(values), ["10", "20", "30"]
    write_table(tmp_path / "next_runs.csv", done)
    return tmp_path / "next_runs.csv", tmp_path / "proposed.csv", table


def data_errors(func, *args) -> str:
    with pytest.raises(DataError) as info:
        func(*args)
    return "\n".join(info.value.errors)


# ------------------------------------------------------------------ the file the user fills in
def test_proposed_table_uses_the_dataset_columns_with_empty_responses(tmp_path):
    t = proposed_table(FACTORS, RESPONSES, CODED, round_no=2, point_type="active_learning", source="AL-iter-2")
    assert list(t.columns) == ["StdOrder", "RunOrder", "PointType", "Source", "Stage", "Width", "Spacing", "C", "R"]
    assert t.StdOrder.tolist() == [1, 2, 3] and set(t.Stage) == {2} and (t.C == "").all()
    assert t.Width.tolist() == [30.0, 40.0, pytest.approx(30 - 10 / 3, rel=1e-9)] and t.Spacing.between(10, 25).all()
    path = write_table(tmp_path / "n.csv", t)
    raw = path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf") and b"# adore_doe-dataset" not in raw          # BOM for Excel, no metadata line


def test_the_filled_file_is_a_valid_experiment_dataset_csv_and_to_csv_output_can_be_read(tmp_path):
    path, _, _ = filled(tmp_path)
    ds = ad.ExperimentDataset.from_csv(path, factors=FACTORS)                             # existing library reader (Q6)
    assert ds.n_runs == 3 and np.allclose(ds.coded, CODED, atol=1e-8) and ds.source.tolist() == ["AL-iter-1"] * 3
    full = ad.ExperimentDataset(FACTORS, CODED)
    full.add_response("C", [1.0, 2.0, 3.0])
    full.add_response("R", [4.0, 5.0, 6.0])
    full.to_csv(tmp_path / "lib.csv")                                                       # with the metadata line
    back = read_measured_csv(tmp_path / "lib.csv", FACTORS, RESPONSES)
    assert np.allclose(back.coded, CODED, atol=1e-8) and back.get_response("R").tolist() == [4.0, 5.0, 6.0]


def test_filled_runs_are_read_back_in_the_proposed_order_even_if_re_sorted(tmp_path):
    path, proposed, table = filled(tmp_path)
    done = table.copy()
    done["C"], done["R"] = ["1", "2", "3"], ["4", "5", "6"]
    write_table(path, done.iloc[[2, 0, 1]])                                                 # sorted differently in a spreadsheet
    out = read_filled_runs(path, proposed, FACTORS, RESPONSES)
    assert list(out.columns) == ["Width", "Spacing", "C", "R"] and out.C.tolist() == [1, 2, 3] and out.R.tolist() == [4, 5, 6]
    assert np.allclose(out.Width, table.Width)


def test_nothing_is_imputed_and_every_problem_names_row_and_column(tmp_path):
    path, proposed, table = filled(tmp_path)
    bad = table.copy()
    bad["C"], bad["R"] = ["", "abc", "inf"], ["1", "2", ""]
    write_table(path, bad)
    text = data_errors(read_filled_runs, path, proposed, FACTORS, RESPONSES)
    for part in ("row 2, column 'C': value is missing", "row 3, column 'C': 'abc' is not a number",
                 "row 4, column 'C': 'inf' is not a finite number", "row 4, column 'R': value is missing"):
        assert part in text, part


def test_edited_factor_values_or_rows_are_rejected(tmp_path):
    path, proposed, table = filled(tmp_path)
    done = table.copy()
    done["C"], done["R"] = ["1", "2", "3"], ["4", "5", "6"]
    edited = done.copy()
    edited.loc[1, "Width"] = 39.0
    write_table(path, edited)
    assert "differs from the proposed value 40" in data_errors(read_filled_runs, path, proposed, FACTORS, RESPONSES)
    for broken in (done.iloc[:2], done.iloc[[0, 1, 1]], done.assign(StdOrder=[1, 2, 9])):
        write_table(path, broken)
        assert "StdOrder must contain exactly [1, 2, 3]" in data_errors(read_filled_runs, path, proposed, FACTORS, RESPONSES)


def test_a_file_with_filled_results_is_never_overwritten(tmp_path):
    path, _, table = filled(tmp_path)
    with pytest.raises(DataError, match="not overwritten"):
        write_table(path, table, RESPONSES, protect=True)
    assert "1.5" in path.read_text(encoding="utf-8-sig")
    empty = tmp_path / "empty.csv"
    write_table(empty, table, RESPONSES, protect=True)
    write_table(empty, table, RESPONSES, protect=True)                                   # nothing filled: may be rewritten


def test_measured_data_problems(tmp_path):
    def write(text, name="m.csv", encoding="utf-8"):
        p = tmp_path / name
        p.write_text(text, encoding=encoding)
        return p

    ok = write("Width,Spacing,C,R,comment\n20,10,1,2,x\n40,25,3,4,y\n")
    ds = read_measured_csv(ok, FACTORS, RESPONSES)                                        # plain table; extra column ignored
    assert ds.n_runs == 2 and np.allclose(ds.coded, [[-1, -1], [1, 1]])
    cases = {
        "Width,C,R\n20,1,2\n": "missing column(s) ['Spacing']",
        "Width;Spacing;C;R\n20;10;1;2\n": "is the separator a comma?",
        "Width,Spacing,C,R\n19,10,1,2\n": "outside the range [20, 40]",
        "Width,Spacing,C,R\n": "no data rows",
        "": "cannot be read",
    }
    for text, expected in cases.items():
        assert expected in data_errors(read_measured_csv, write(text), FACTORS, RESPONSES), expected
    big5 = write("Width,Spacing,C,R,備註\n20,10,1,2,好\n", "b.csv", "cp950")
    assert "CSV UTF-8" in data_errors(read_measured_csv, big5, FACTORS, RESPONSES)
    assert "does not exist" in data_errors(read_measured_csv, tmp_path / "none.csv", FACTORS, RESPONSES)


def test_design_files_hold_factors_only(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("Width,Spacing\n20,10\n30,17.5\n", encoding="utf-8")
    assert np.allclose(read_design_csv(p, FACTORS), [[-1, -1], [0, 0]])
    p.write_text("Width,Spacing,C\n20,10,5\n", encoding="utf-8")
    assert "data.results_csv" in data_errors(read_design_csv, p, FACTORS)


# ------------------------------------------------------------------ run directory
def test_create_writes_the_layout_snapshot_environment_and_state(tmp_path):
    run = RunDirectory.create(config(tmp_path))
    assert run.path.parent == tmp_path / "runs" / "demo"                                  # relative to the configuration folder
    for name in ("config.snapshot.yaml", "environment.json", "state.json", "log.txt", "data", "rounds", "results", "report"):
        assert (run.path / name).exists(), name
    s = run.state
    assert s["status"] == "created" and s["stage"] == "setup" and s["round"] == 0 and s["seed"] == 11 and s["seed_from_config"]
    env = json.loads((run.path / "environment.json").read_text(encoding="utf-8"))
    assert env["python"] == environment_info()["python"] and env["packages"]["numpy"]
    again = RunDirectory.open(run.path)
    assert again.config == run.config and again.seed == 11 and again.state["warnings"] == []


def test_a_missing_seed_is_generated_once_and_recorded_and_runs_never_collide(tmp_path):
    cfg = config(tmp_path, seed=None)
    a, b = RunDirectory.create(cfg), RunDirectory.create(cfg)
    assert a.path != b.path and not a.state["seed_from_config"] and isinstance(a.seed, int)
    assert RunDirectory.open(a.path).seed == a.seed                                        # the same seed after reopening
    RunDirectory.create(cfg, run_id="fixed")
    with pytest.raises(RunError, match="already exists"):
        RunDirectory.create(cfg, run_id="fixed")


def test_state_machine_allows_only_legal_transitions_and_records_history(tmp_path):
    run = RunDirectory.create(config(tmp_path))
    with pytest.raises(RunError, match="cannot go from"):
        run.set_state("completed")
    run.set_state("running", "design")
    run.set_state("running", "active_learning", round_no=1)
    run.set_state("waiting_for_results")
    with pytest.raises(RunError, match="cannot go from"):
        run.set_state("completed")
    run.set_state("running")
    with pytest.raises(RunError, match="needs a reason"):
        run.set_state("stopped")
    with pytest.raises(RunError, match="unknown status"):
        run.set_state("paused")
    with pytest.raises(RunError, match="unknown stage"):
        run.set_state("running", "cooking")
    run.ensure_resumable()
    run.set_state("stopped", reason="validation_failed")
    for status in ("running", "completed", "stopped"):
        with pytest.raises(RunError):
            run.set_state(status, reason="x")
    with pytest.raises(RunError, match="cannot be resumed"):
        RunDirectory.open(run.path).ensure_resumable()
    hist = RunDirectory.open(run.path).state["history"]
    assert [h["status"] for h in hist] == ["running", "running", "waiting_for_results", "running", "stopped"]
    assert hist[-1]["reason"] == "validation_failed" and hist[-1]["round"] == 1
    assert not list(run.path.glob("*.tmp")) and "status=stopped" in (run.path / "log.txt").read_text(encoding="utf-8")


def test_a_failed_run_may_be_resumed_a_completed_one_may_not(tmp_path):
    run = RunDirectory.create(config(tmp_path))
    run.set_state("running", "modeling")
    run.set_state("failed", reason="disk full")
    run.ensure_resumable()
    run.set_state("running")
    run.set_state("completed")
    with pytest.raises(RunError, match="cannot be resumed"):
        run.ensure_resumable()


def test_open_refuses_tampered_or_damaged_runs(tmp_path):
    with pytest.raises(RunError, match="not a run directory"):
        RunDirectory.open(tmp_path)
    run = RunDirectory.create(config(tmp_path))
    snap = run.path / "config.snapshot.yaml"
    original = snap.read_bytes()
    snap.write_bytes(original.replace(b"n_max: 20", b"n_max: 99"))
    with pytest.raises(RunError, match="was modified"):
        RunDirectory.open(run.path)
    snap.write_bytes(original)
    state = json.loads((run.path / "state.json").read_text(encoding="utf-8"))
    (run.path / "state.json").write_text(json.dumps({**state, "schema_version": 9}), encoding="utf-8")
    with pytest.raises(RunError, match="schema version"):
        RunDirectory.open(run.path)
    (run.path / "state.json").write_text("{", encoding="utf-8")
    with pytest.raises(RunError, match="damaged"):
        RunDirectory.open(run.path)


def test_a_changed_environment_is_recorded_as_a_warning_not_hidden(tmp_path):
    run = RunDirectory.create(config(tmp_path))
    env = json.loads((run.path / "environment.json").read_text(encoding="utf-8"))
    env["packages"]["numpy"] = "0.0.1"
    (run.path / "environment.json").write_text(json.dumps(env), encoding="utf-8")
    first = RunDirectory.open(run.path)
    w = first.state["warnings"]
    assert len(w) == 1 and w[0]["code"] == "environment_changed" and "numpy 0.0.1 ->" in w[0]["message"]
    second = RunDirectory.open(run.path)
    assert len(second.state["warnings"]) == 1 and second.state["warnings"][0]["count"] == 2
    assert environment_differences(env, env) == []


def test_python_warnings_are_captured_persisted_and_still_shown(tmp_path):
    run = RunDirectory.create(config(tmp_path))
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        with run.capture_warnings("modeling"):
            warnings.warn("no residual degrees of freedom", ad.InferenceWarning)
            warnings.warn("no residual degrees of freedom", ad.InferenceWarning)
    assert len(shown) == 2                                                                   # re-emitted: nothing hidden
    with pytest.raises(ValueError):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with run.capture_warnings("optimization"):
                warnings.warn("before the crash", UserWarning)
                raise ValueError("boom")
    got = {(w["stage"], w["code"], w["message"]): w["count"] for w in RunDirectory.open(run.path).state["warnings"]}
    assert got[("modeling", "InferenceWarning", "no residual degrees of freedom")] == 2
    assert got[("optimization", "UserWarning", "before the crash")] == 1                      # kept even though the block failed


def test_data_snapshots_are_hashed_and_changes_detected(tmp_path):
    run = RunDirectory.create(config(tmp_path))
    a, b = run.path / "data" / "a.csv", run.path / "data" / "b.csv"
    a.write_text("x\n1\n", encoding="utf-8")
    b.write_text("x\n2\n", encoding="utf-8")
    run.record_file(a)
    run.record_file(b)
    assert run.changed_files() == []
    a.write_text("x\n9\n", encoding="utf-8")
    b.unlink()
    assert sorted(RunDirectory.open(run.path).changed_files()) == ["data/a.csv: modified", "data/b.csv: missing"]
    with pytest.raises(RunError, match="not inside"):
        run.record_file(tmp_path / "outside.csv")


def test_pause_fill_and_resume_cycle(tmp_path):
    run = RunDirectory.create(config(tmp_path))
    run.set_state("running", "active_learning", round_no=1)
    folder = run.round_dir(1)
    table = proposed_table(FACTORS, RESPONSES, CODED, round_no=1, point_type="active_learning", source="AL-iter-1")
    write_table(folder / "proposed.csv", table)
    run.record_file(folder / "proposed.csv")
    write_table(folder / "next_runs.csv", table, RESPONSES, protect=True)
    run.set_state("waiting_for_results")
    again = RunDirectory.open(run.path)                                                        # e.g. the next day
    again.ensure_resumable()
    assert again.status == "waiting_for_results" and again.state["round"] == 1 and again.changed_files() == []
    assert "value is missing" in data_errors(read_filled_runs, folder / "next_runs.csv", folder / "proposed.csv", FACTORS, RESPONSES)
    done = table.copy()
    done["C"], done["R"] = ["1", "2", "3"], ["4", "5", "6"]
    write_table(folder / "next_runs.csv", done)
    out = read_filled_runs(folder / "next_runs.csv", folder / "proposed.csv", FACTORS, RESPONSES)
    again.set_state("running")
    assert len(out) == 3 and again.status == "running" and again.changed_files() == []           # next_runs.csv is editable
