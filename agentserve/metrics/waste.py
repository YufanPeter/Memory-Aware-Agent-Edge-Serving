"""GPU memory waste of tool-call interceptions (InferCept, Abhyankar et al., ICML'24).

An interception is the gap between a step's request_done and the task's next
request_dispatch with at least one tool call in between. Its KV either stays
resident (preserve), is erased and recomputed (discard), or is saved and restored
(swap). Waste is KV memory that is held without producing tokens, in token·s
(multiply by bytes/token for byte·s):

  preserve  C x hold_s                         C = context after the step, held from the
                                               end of the step until eviction or reuse
  discard   T_rec x (R + C_other)              R = recomputed tokens (reuse_miss_tokens),
                                               T_rec = R x that request's prefill s/token,
                                               C_other = KV of the other running requests
  swap      sum over save/restore of T_op x (C + C_running)

These are the paper's Eq. 1-3 applied to what actually happened, so a policy's
total can be compared to `oracle`: per interception, the minimum of the three
choices (preserve over the tool duration T_INT, discard at this run's prefill rate,
swap at this run's swap rate), i.e. InferCept's min-waste decision with hindsight.

Without an evict event (always the case for retention `server`), the KV counts as
preserved for the whole gap unless more than LOST_FRAC of the context was recomputed;
then it is "lost": discarded at an unknown time, charged no hold time (a lower bound).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

KINDS = ("request_done", "request_dispatch", "tool_start", "tool_end", "slot_evict", "slot_restore")
LOST_FRAC = 0.5  # without an evict event, KV counts as lost if more than this share was recomputed


def _num(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(v) else v


def interceptions(ev: pd.DataFrame) -> pd.DataFrame:
    if ev.empty:
        return pd.DataFrame()
    e = ev[ev.kind.isin(KINDS)].copy()
    if e.empty:
        return pd.DataFrame()
    owner = e["owner"] if "owner" in e else pd.Series(None, index=e.index)
    e["tid"] = e["task_id"].where(e["task_id"].notna(), owner) if "task_id" in e else owner
    e = e[e.tid.notna()]

    rates = _prefill_rates(e)
    rows: list[dict[str, Any]] = []
    for tid, g in e.groupby("tid", sort=False):
        cur: dict[str, Any] | None = None     # open gap after a request_done
        pend: dict[str, Any] | None = None    # closed by a dispatch, waiting for its request_done
        for r in g.to_dict("records"):
            k = r["kind"]
            if k == "request_done":
                if pend is not None:
                    rows.append(_finish(pend, r, rates))
                    pend = None
                cur = None
                if r.get("status") == "ok":
                    cur = {"task_id": tid, "t_idle": r["t"], "C": int(_num(r.get("prompt_tokens"))
                                                                     + _num(r.get("completion_tokens"))),
                           "tool_s": 0.0, "n_tools": 0, "t_tool": None, "t_evict": None, "mode": None,
                           "swap_waste": 0.0, "swap_s": 0.0}
            elif cur is None:
                continue
            elif k == "tool_start":
                cur["n_tools"] += 1
                cur["t_tool"] = r["t"]
            elif k == "tool_end" and cur["t_tool"] is not None:
                cur["tool_s"] += r["t"] - cur["t_tool"]
                cur["t_tool"] = None
            elif k in ("slot_evict", "slot_restore"):
                if k == "slot_evict" and cur["t_evict"] is None:
                    cur["t_evict"], cur["mode"] = r["t"], r.get("mode")
                if k == "slot_restore" or r.get("mode") == "swap":
                    op_s = _num(r.get("ms")) / 1e3
                    cur["swap_s"] += op_s
                    cur["swap_waste"] += op_s * (_num(r.get("tokens")) + _num(r.get("kv_active")))
            elif k == "request_dispatch":
                if cur["n_tools"]:
                    cur["t_dispatch"] = r["t"]
                    cur["kv_others"] = _num(r.get("kv_others"))
                    pend = cur
                cur = None
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    batch = df.C + df.kv_others
    df["oracle_preserve"] = df.tool_s * df.C
    df["oracle_discard"] = df.C * rates["median"] * batch
    sw = df[df.fate == "swap"]
    if sw.C.sum() > 0:  # measured save+restore seconds per token (paper: 2 x T_swap)
        df["oracle_swap"] = df.C * (sw.swap_s.sum() / sw.C.sum()) * batch
    else:
        df["oracle_swap"] = np.inf
    df["oracle"] = df[["oracle_preserve", "oracle_discard", "oracle_swap"]].min(axis=1)
    return df


def _prefill_rates(e: pd.DataFrame) -> dict[str, float]:
    """Per-request prefill s/token (by request_id) plus the run median as fallback."""
    rd = e[e.kind == "request_done"]
    out: dict[str, float] = {}
    if not rd.empty and "prefill_ms" in rd:
        new = (rd.prompt_tokens - rd.cached_tokens).astype(float)
        rate = (rd.prefill_ms.astype(float) / 1e3 / new).where(new > 16)
        out = {rid: float(v) for rid, v in zip(rd.request_id, rate) if pd.notna(v)}
    vals = list(out.values())
    out["median"] = float(np.median(vals)) if vals else 1e-3
    return out


def _finish(gap: dict[str, Any], done: dict[str, Any], rates: dict[str, float]) -> dict[str, Any]:
    R = int(_num(done.get("reuse_miss_tokens")))
    rate = rates.get(done.get("request_id"), rates["median"])
    t_rec = R * rate
    if gap["t_evict"] is not None:
        hold = gap["t_evict"] - gap["t_idle"]
        fate = "swap" if gap["mode"] == "swap" else "discard"
    elif R > LOST_FRAC * gap["C"]:
        hold, fate = 0.0, "lost"
    else:
        # The re-encoded tail (the agent re-renders the end of its last turn) is paid by
        # every policy, so it is not charged to the interception.
        hold, fate = gap["t_dispatch"] - gap["t_idle"], "preserve"
        t_rec = 0.0
    return {
        "task_id": gap["task_id"], "t_idle": gap["t_idle"], "t_dispatch": gap["t_dispatch"],
        "C": gap["C"], "tool_s": gap["tool_s"], "n_tools": gap["n_tools"], "fate": fate,
        "mode": gap["mode"], "hold_s": hold, "recompute_tokens": R, "recompute_s": t_rec,
        "kv_others": gap["kv_others"], "swap_s": gap["swap_s"],
        "waste_preserve": gap["C"] * hold,
        "waste_discard": t_rec * (R + gap["kv_others"]) if t_rec else 0.0,
        "waste_swap": gap["swap_waste"],
    }


def waste_summary(ev: pd.DataFrame, kv_budget: float | None, makespan: float) -> dict[str, Any]:
    df = interceptions(ev)
    if df.empty:
        return {"interceptions": 0}
    df["waste"] = df.waste_preserve + df.waste_discard + df.waste_swap
    out: dict[str, Any] = {"interceptions": len(df)}
    for fate in ("preserve", "discard", "swap", "lost"):
        out[f"interceptions_{fate}"] = int((df.fate == fate).sum())
    for part in ("preserve", "discard", "swap"):
        out[f"mem_waste_{part}_tok_s"] = float(df[f"waste_{part}"].sum())
    out["mem_waste_tok_s"] = float(df.waste.sum())
    out["mem_waste_oracle_tok_s"] = float(df.oracle.sum())
    out["mem_waste_vs_oracle"] = out["mem_waste_tok_s"] / out["mem_waste_oracle_tok_s"] \
        if out["mem_waste_oracle_tok_s"] > 0 else np.nan
    if kv_budget and makespan > 0:
        out["mem_waste_pct"] = 100 * out["mem_waste_tok_s"] / (kv_budget * makespan)
    out["kv_hold_s_mean"] = float(df.hold_s.mean())
    out["tool_s_mean"] = float(df.tool_s.mean())
    return out
