#!/usr/bin/env python3
"""Summarize a company-agent traces.jsonl file or run-artifact directory."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


READ_TOOLS = {"get_state", "get_reports", "read_notes"}


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("could not read JSON file %s: %s" % (path, exc)) from exc


def _trace_files(source: Path) -> List[Path]:
    if source.is_file():
        if source.suffix.lower() != ".jsonl":
            raise ValueError("input file must have a .jsonl extension: %s" % source)
        return [source]
    if not source.is_dir():
        raise ValueError("input path does not exist: %s" % source)
    paths = sorted(source.rglob("traces.jsonl"))
    if not paths:
        raise ValueError("no traces.jsonl files found in %s" % source)
    return paths


def _load_traces(paths: Sequence[Path]) -> List[Tuple[Path, Dict[str, Any]]]:
    traces: List[Tuple[Path, Dict[str, Any]]] = []
    for path in paths:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise ValueError("could not read trace file %s: %s" % (path, exc)) from exc
        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    "%s:%d is not valid JSON: %s" % (path, line_number, exc)
                ) from exc
            if not isinstance(row, dict) or not isinstance(row.get("days"), list):
                raise ValueError(
                    "%s:%d must contain an object with a days array"
                    % (path, line_number)
                )
            traces.append((path, row))
    if not traces:
        raise ValueError("trace files contain no trace records")
    return traces


def _observation_retry(observation: Any) -> Optional[bool]:
    if not isinstance(observation, dict):
        return None
    retry = observation.get("retry")
    if isinstance(retry, bool):
        return retry
    result = observation.get("result")
    if isinstance(result, dict) and isinstance(result.get("retry"), bool):
        return result["retry"]
    return None


def _observation_succeeded(observation: Any) -> bool:
    if _observation_retry(observation) is not None:
        return False
    if not isinstance(observation, dict):
        return True
    if "error" in observation:
        return False
    result = observation.get("result")
    return not (isinstance(result, dict) and "error" in result)


def _args_key(raw_args: Any) -> str:
    args = raw_args
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args)
        except json.JSONDecodeError:
            pass
    return json.dumps(args, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _collect_trace_metrics(
    traces: Sequence[Tuple[Path, Dict[str, Any]]],
) -> Dict[str, Any]:
    tool_calls: Counter[str] = Counter()
    retry_true = 0
    retry_false = 0
    corrections = 0
    read_calls = 0
    repeated_reads = 0
    status_counts: Counter[str] = Counter()
    day_statuses: List[Dict[str, Any]] = []
    trace_profit = 0.0
    trace_weighted_tokens = 0.0

    for path, trace in traces:
        scenario_id = str(trace.get("scenario_id", path.stem))
        for day in trace["days"]:
            if not isinstance(day, dict):
                raise ValueError("each trace day in %s must be an object" % path)
            day_number = day.get("day", "?")
            status = str(day.get("status", "unknown"))
            status_counts[status] += 1
            day_statuses.append(
                {
                    "run": path.parent.name,
                    "scenario_id": scenario_id,
                    "day": day_number,
                    "status": status,
                }
            )
            trace_profit += float(day.get("day_profit", 0) or 0)
            trace_weighted_tokens += float(day.get("weighted_tokens", 0) or 0)

            steps = day.get("steps", [])
            if not isinstance(steps, list):
                raise ValueError("steps in %s must be an array" % path)
            read_signatures: Counter[Tuple[str, str]] = Counter()
            pending_retries = set()
            for step in steps:
                if not isinstance(step, dict):
                    raise ValueError("each trace step in %s must be an object" % path)
                tool = str(step.get("tool", "unknown"))
                tool_calls[tool] += 1
                observation = step.get("observation")
                retry = _observation_retry(observation)
                if retry is True:
                    retry_true += 1
                    pending_retries.add(tool)
                elif retry is False:
                    retry_false += 1
                    pending_retries.discard(tool)
                elif tool in pending_retries and _observation_succeeded(observation):
                    corrections += 1
                    pending_retries.remove(tool)
                if tool in READ_TOOLS:
                    read_calls += 1
                    read_signatures[(tool, _args_key(step.get("args", {})))] += 1

            repeated_reads += sum(count - 1 for count in read_signatures.values())

    return {
        "trace_count": len(traces),
        "tool_calls": dict(sorted(tool_calls.items())),
        "total_tool_calls": sum(tool_calls.values()),
        "read_calls": read_calls,
        "repeated_read_calls": repeated_reads,
        "repeated_read_percentage": (
            100.0 * repeated_reads / read_calls if read_calls else 0.0
        ),
        "retry_true": retry_true,
        "retry_false": retry_false,
        "corrections_after_retry": corrections,
        "retry_correction_percentage": 100.0 * corrections / retry_true if retry_true else 0.0,
        "day_status_counts": dict(sorted(status_counts.items())),
        "day_statuses": day_statuses,
        "trace_profit": trace_profit,
        "trace_weighted_tokens": trace_weighted_tokens,
    }


def _artifact_paths(
    source: Path,
    trace_paths: Sequence[Path],
    summary_arg: Optional[Path],
    pass_k_arg: Optional[Path],
) -> Tuple[List[Path], List[Path]]:
    if summary_arg is not None:
        summaries = [summary_arg]
    elif source.is_dir():
        summaries = sorted(source.rglob("summary.json"))
    else:
        sibling = source.parent / "summary.json"
        summaries = [sibling] if sibling.is_file() else []

    if pass_k_arg is not None:
        pass_k_files = [pass_k_arg]
    elif source.is_dir():
        pass_k_files = sorted(source.rglob("pass_k.json"))
        if not pass_k_files:
            pass_k_files = [
                parent / "pass_k.json"
                for parent in source.parents
                if (parent / "pass_k.json").is_file()
            ][:1]
    else:
        pass_k_files = []
        for parent in source.parents:
            candidate = parent / "pass_k.json"
            if candidate.is_file():
                pass_k_files = [candidate]
                break

    return summaries, pass_k_files


def _summary_metrics(paths: Sequence[Path]) -> Optional[Dict[str, float]]:
    if not paths:
        return None
    profit = 0.0
    weighted_tokens = 0.0
    for path in paths:
        payload = _read_json(path)
        episodes = payload.get("episodes") if isinstance(payload, dict) else None
        if not isinstance(episodes, list):
            raise ValueError("%s must contain an episodes array" % path)
        for episode in episodes:
            if not isinstance(episode, dict):
                raise ValueError("each episode in %s must be an object" % path)
            profit += float(episode.get("net_profit", 0) or 0)
            weighted_tokens += float(episode.get("weighted_tokens", 0) or 0)
    return {"profit": profit, "weighted_tokens": weighted_tokens}


def analyze(
    input_path: Path,
    summary_path: Optional[Path] = None,
    pass_k_path: Optional[Path] = None,
) -> Dict[str, Any]:
    source = input_path.resolve()
    trace_paths = _trace_files(source)
    traces = _load_traces(trace_paths)
    metrics = _collect_trace_metrics(traces)
    summary_paths, pass_k_paths = _artifact_paths(
        source, trace_paths, summary_path, pass_k_path
    )
    summary = _summary_metrics(summary_paths)
    if summary is None:
        profit = metrics["trace_profit"]
        weighted_tokens = metrics["trace_weighted_tokens"]
    else:
        profit = summary["profit"]
        weighted_tokens = summary["weighted_tokens"]
    metrics["profit"] = profit
    metrics["weighted_tokens"] = weighted_tokens
    metrics["profit_per_1000_weighted_tokens"] = (
        1000.0 * profit / weighted_tokens if weighted_tokens else None
    )
    metrics["summary_files"] = [str(path) for path in summary_paths]
    metrics["pass_k_reports"] = [
        {"path": str(path), "report": _read_json(path)} for path in pass_k_paths
    ]
    return metrics


def _print_report(report: Dict[str, Any]) -> None:
    print("Trace records: %d" % report["trace_count"])
    print("Tool calls: %d" % report["total_tool_calls"])
    for tool, count in report["tool_calls"].items():
        print("  %-20s %d" % (tool, count))
    print(
        "Repeated reads: %d/%d (%.1f%%)"
        % (
            report["repeated_read_calls"],
            report["read_calls"],
            report["repeated_read_percentage"],
        )
    )
    print(
        "Retries: retry=True %d; retry=False %d; corrections after retry %d (%.1f%%)"
        % (
            report["retry_true"],
            report["retry_false"],
            report["corrections_after_retry"],
            report["retry_correction_percentage"],
        )
    )
    print("Day statuses:")
    for status, count in report["day_status_counts"].items():
        print("  %-20s %d" % (status, count))
    for row in report["day_statuses"]:
        print(
            "  %s / %s / day %s: %s"
            % (row["run"], row["scenario_id"], row["day"], row["status"])
        )

    if report["weighted_tokens"]:
        print(
            "Profit: %.2f; weighted tokens: %.1f; profit per 1,000 weighted tokens: %.2f"
            % (
                report["profit"],
                report["weighted_tokens"],
                report["profit_per_1000_weighted_tokens"],
            )
        )
    else:
        print(
            "Profit: %.2f; weighted tokens: 0.0; profit per 1,000 weighted tokens: n/a"
            % report["profit"]
        )

    if report["pass_k_reports"]:
        print("pass_k.json:")
        for item in report["pass_k_reports"]:
            pass_k = item["report"]
            if not isinstance(pass_k, dict):
                print("  %s: invalid report (expected a JSON object)" % item["path"])
                continue
            print(
                "  %s: pass^%s %s/%s (%.1f%%); pass@%s %s/%s (%.1f%%)"
                % (
                    item["path"],
                    pass_k.get("k", "?"),
                    pass_k.get("pass_k_count", "?"),
                    pass_k.get("scenarios_total", "?"),
                    100.0 * float(pass_k.get("pass_k_rate", 0) or 0),
                    pass_k.get("k", "?"),
                    pass_k.get("pass_at_k_count", "?"),
                    pass_k.get("scenarios_total", "?"),
                    100.0 * float(pass_k.get("pass_at_k_rate", 0) or 0),
                )
            )
    else:
        print("pass_k.json: not found")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analyze company-agent traces and run artifacts."
    )
    parser.add_argument(
        "input",
        type=Path,
        help="a traces.jsonl file or a directory containing run artifacts",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        help="use this summary.json instead of automatically discovered summaries",
    )
    parser.add_argument(
        "--pass-k",
        type=Path,
        help="read this pass_k.json instead of automatically discovering it",
    )
    args = parser.parse_args(argv)
    try:
        report = analyze(args.input, args.summary, args.pass_k)
    except (OSError, ValueError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2
    _print_report(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
