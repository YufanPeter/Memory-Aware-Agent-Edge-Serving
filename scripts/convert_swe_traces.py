"""Convert nebius/SWE-agent-trajectories parquet into the trace-replay JSONL format.

One line per trajectory:
    {"id", "source", "system", "query",
     "turns": [{"out_tokens", "tool", "arg", "obs", "tool_s"}, ...],
     "meta": {...}}

`out_tokens` is the recorded assistant reply length (chars / --chars-per-token);
`tool` is the command class of the reply's action (read / search / edit / run),
or null on the final turn (submit, or the trajectory just ends); `obs` is the
recorded environment output; `tool_s` is null (the dataset has no timings, so
tool latency comes from the delay models in the experiment config).

    uv run python scripts/convert_swe_traces.py data/traces/swe_agent_raw/data/train-00000-of-00012.parquet \
        data/traces/swe_agent.jsonl --limit 400
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import pandas as pd

_BLOCK = re.compile(r"```[^\n]*\n(.*?)```", re.S)

# SWE-agent's own commands plus the shell commands that show up in the logs.
TOOL_CLASSES = {
    "read": {"open", "goto", "scroll_down", "scroll_up", "cat", "head", "tail", "next_match", "pwd"},
    "search": {"search_dir", "search_file", "find_file", "find", "grep", "ls", "cd"},
    "edit": {"edit", "create", "rm", "mv", "cp", "touch", "mkdir", "chmod", "echo", "sed"},
}


def classify(text: str) -> tuple[str | None, str]:
    """(tool class, command) of an assistant reply; class None means the agent submits."""
    blocks = _BLOCK.findall(text or "")
    cmd = blocks[-1].strip() if blocks else ""
    head = re.split(r"[\s(.;]", cmd, maxsplit=1)[0] if cmd else ""
    if head == "submit":
        return None, cmd
    for cls, names in TOOL_CLASSES.items():
        if head in names:
            return cls, cmd
    return "run", cmd  # python, pytest, flake8, project CLIs, ...


def convert(traj, cpt: float, max_obs_chars: int) -> dict | None:
    if len(traj) < 3 or traj[0]["role"] != "system" or traj[1]["role"] != "user":
        return None
    system, query = traj[0].get("system_prompt") or "", traj[1].get("text") or ""
    turns: list[dict] = []
    for e in traj[2:]:
        text = e.get("text") or ""
        if e["role"] == "ai":
            tool, cmd = classify(text)
            turns.append({"out_tokens": max(1, math.ceil(len(text) / cpt)), "tool": tool, "arg": cmd,
                          "obs": "", "tool_s": None})
            if tool is None:
                break
        elif turns:  # environment output for the last action
            turns[-1]["obs"] += text[:max_obs_chars]
    if not turns:
        return None
    turns[-1]["tool"] = None  # whatever happens, the replay ends after the last reply
    return {"system": system, "query": query, "turns": turns}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--limit", type=int, default=400, help="trajectories to keep")
    ap.add_argument("--min-turns", type=int, default=5)
    ap.add_argument("--max-obs-chars", type=int, default=16000, help="cap one observation (runaway outputs)")
    ap.add_argument("--chars-per-token", type=float, default=3.6)
    ap.add_argument("--resolved-only", action="store_true")
    args = ap.parse_args()

    df = pd.read_parquet(args.src)
    if args.resolved_only:
        df = df[df.target]
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(args.dst, "w") as fh:
        for r in df.itertuples(index=False):
            traj = json.loads(r.trajectory) if isinstance(r.trajectory, str) else list(r.trajectory)
            rec = convert(traj, args.chars_per_token, args.max_obs_chars)
            if rec is None or len(rec["turns"]) < args.min_turns:
                continue
            rec = {"id": f"{r.instance_id}:{n}", "source": "nebius/SWE-agent-trajectories", **rec,
                   "meta": {"model": r.model_name, "resolved": bool(r.target), "exit_status": r.exit_status}}
            fh.write(json.dumps(rec) + "\n")
            n += 1
            if n >= args.limit:
                break
    print(f"wrote {n} trajectories to {args.dst}")


if __name__ == "__main__":
    main()
