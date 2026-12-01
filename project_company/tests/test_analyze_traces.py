import json

from tools.analyze_traces import analyze, main


def _write_json(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_analyzer_reports_trace_metrics_and_pass_k(tmp_path, capsys):
    run_dir = tmp_path / "run_1"
    run_dir.mkdir()
    trace = {
        "scenario_id": "scenario-1",
        "days": [
            {
                "day": 1,
                "status": "committed",
                "weighted_tokens": 400,
                "day_profit": 20,
                "steps": [
                    {
                        "tool": "get_state",
                        "args": "{}",
                        "observation": {"result": {}},
                    },
                    {
                        "tool": "get_state",
                        "args": "{}",
                        "observation": {"result": {}},
                    },
                    {
                        "tool": "place_order",
                        "args": '{"qty":0}',
                        "observation": {"error": "invalid args", "retry": True},
                    },
                    {
                        "tool": "set_price",
                        "args": '{"price":20}',
                        "observation": {"result": {}},
                    },
                    {
                        "tool": "place_order",
                        "args": '{"qty":10}',
                        "observation": {"result": {"qty": 10}},
                    },
                    {
                        "tool": "commit_day",
                        "args": "{}",
                        "observation": {"result": {}},
                    },
                ],
            },
            {
                "day": 2,
                "status": "no_commit",
                "weighted_tokens": 600,
                "day_profit": 30,
                "steps": [
                    {
                        "tool": "get_reports",
                        "args": "{}",
                        "observation": {"error": "blocked", "retry": False},
                    },
                    {
                        "tool": "place_order",
                        "args": '{"qty":0}',
                        "observation": {"error": "invalid args", "retry": True},
                    },
                    {
                        "tool": "set_price",
                        "args": '{"price":30}',
                        "observation": {"result": {}},
                    },
                ],
            },
        ],
    }
    (run_dir / "traces.jsonl").write_text(
        json.dumps(trace) + "\n", encoding="utf-8"
    )
    _write_json(
        run_dir / "summary.json",
        {"episodes": [{"net_profit": 50, "weighted_tokens": 1000}]},
    )
    _write_json(
        tmp_path / "pass_k.json",
        {
            "k": 3,
            "pass_k_count": 1,
            "scenarios_total": 2,
            "pass_k_rate": 0.5,
            "pass_at_k_count": 2,
            "pass_at_k_rate": 1.0,
        },
    )

    report = analyze(tmp_path)

    assert report["tool_calls"] == {
        "commit_day": 1,
        "get_reports": 1,
        "get_state": 2,
        "place_order": 3,
        "set_price": 2,
    }
    assert report["read_calls"] == 3
    assert report["repeated_read_calls"] == 1
    assert report["repeated_read_percentage"] == 100 / 3
    assert report["retry_true"] == 2
    assert report["retry_false"] == 1
    assert report["corrections_after_retry"] == 1
    assert report["retry_correction_percentage"] == 50
    assert report["day_status_counts"] == {"committed": 1, "no_commit": 1}
    assert report["profit_per_1000_weighted_tokens"] == 50
    assert report["pass_k_reports"][0]["report"]["k"] == 3

    assert main([str(tmp_path)]) == 0
    output = capsys.readouterr().out
    assert "Repeated reads: 1/3 (33.3%)" in output
    assert "corrections after retry 1 (50.0%)" in output
    assert "pass^3 1/2 (50.0%)" in output

    assert main([str(run_dir / "traces.jsonl")]) == 0
    assert "profit per 1,000 weighted tokens: 50.00" in capsys.readouterr().out
