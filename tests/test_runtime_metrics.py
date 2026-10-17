import json
import time

from runtime_metrics import RuntimeRecorder, write_resource_report


def test_runtime_recorder_accumulates_completed_stages_across_resumes(tmp_path):
    path = tmp_path / "runtime.json"
    first = RuntimeRecorder(path, protocol_id="p", subject=2, model="m")
    with first.stage("fit"):
        time.sleep(0.01)
    first_value = json.loads(path.read_text())["timing_seconds"]["fit"]

    resumed = RuntimeRecorder(path, protocol_id="p", subject=2, model="m")
    with resumed.stage("fit"):
        time.sleep(0.01)
    payload = json.loads(path.read_text())

    assert payload["completed_stage_events"]["fit"] == 2
    assert payload["timing_seconds"]["fit"] > first_value
    assert payload["total_active_seconds"] == payload["timing_seconds"]["fit"]
    assert payload["peak_process_ram_mb"] > 0


def test_resource_report_separates_feature_and_encoding_time(tmp_path):
    cache = tmp_path / "cache"
    output = tmp_path / "output"
    cache.mkdir()
    output.mkdir()
    feature = RuntimeRecorder(cache / "runtime_metrics.json", component="features")
    model = RuntimeRecorder(output / "runtime_metrics.json", component="encoding")
    with feature.stage("feature_extraction"):
        time.sleep(0.005)
    with model.stage("fit"):
        time.sleep(0.005)

    report = write_resource_report(output, cache, subject=1, model="test")

    assert report["feature_seconds"] > 0
    assert report["encoding_seconds"] > 0
    assert report["end_to_end_active_seconds"] > report["encoding_seconds"]


def test_interleaved_recorders_do_not_overwrite_completed_stages(tmp_path):
    path = tmp_path / "runtime.json"
    first = RuntimeRecorder(path, protocol_id="p")
    second = RuntimeRecorder(path, protocol_id="p")
    with first.stage("candidate_build"):
        time.sleep(0.002)
    with second.stage("fit"):
        time.sleep(0.002)
    with first.stage("evaluation"):
        time.sleep(0.002)

    payload = json.loads(path.read_text())
    assert set(payload["timing_seconds"]) == {"candidate_build", "fit", "evaluation"}
    assert payload["completed_stage_events"] == {
        "candidate_build": 1,
        "fit": 1,
        "evaluation": 1,
    }
