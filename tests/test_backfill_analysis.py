from analysis.kv_backfill import difference_f1, dispatch_metrics, exact_less


def test_dispatch_uses_post_gate_time():
    events = [
        {"type": "task_arrive", "task_id": "t1", "t": 1.0},
        {"type": "req_start", "task_id": "t1", "step": 1, "t": 1.5},
        {"type": "req_end", "task_id": "t1", "step": 1, "t_start": 2.0, "t": 2.5},
        {"type": "tool_end", "task_id": "t1", "step": 1, "t": 3.0},
        {"type": "req_end", "task_id": "t1", "step": 2, "t_start": 3.5, "t": 4.0},
        {"type": "task_arrive", "task_id": "t2", "t": 4.0},
        {"type": "req_end", "task_id": "t2", "step": 1, "t_start": None, "t": 4.5},
    ]
    row = dispatch_metrics(events)
    assert row["arrival_first_p95_s"] == 1.0 and row["missing_first"] == 1
    assert row["resume_p95_s"] == 0.5 and row["resume_dispatches"] == 1


def test_paired_inference_uses_runs_for_latency_and_questions_for_f1():
    assert exact_less([-1.0] * 6) == 1 / 64
    assert exact_less([0.0] * 6) == 1
    f1 = difference_f1([({"a": 0.0, "b": 1.0}, {"a": 1.0, "b": 1.0}),
                        ({"a": 1.0, "b": 0.0}, {"a": 0.0, "b": 0.0})])
    assert f1 == {"questions": 2, "delta": 0, "ci95": (0, 0)}
