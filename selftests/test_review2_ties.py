"""Review F5 (display only): Agent scores closer than the cost of one more missed long-context retrieval are marked
as ties, pairwise between neighbours only (agent_tie_with = the next-lower model), with the cost computed from the
run's own settings (agent_miss_cost). Not transitive. No score changes."""
from __future__ import annotations

import copy

import pytest

from llmbench import scoring
from llmbench.config import load_config
from llmbench.reload import rows_from_json
from llmbench.reporting.json_out import _model_entry
from llmbench.scoring import blank, finalize, one_miss_cost, tie_lines


@pytest.fixture
def cfg(monkeypatch):
    import os
    for k in list(os.environ):
        if k.startswith(("EVAL_", "AGENT_", "LONGCTX_", "BUDGET_", "MIN_")):
            monkeypatch.delenv(k, raising=False)
    return load_config()


def _row(name, lc, mmlu=90.0, tools=100.0, n=96, lc_n=None, tps=120.0):
    r = blank(name)
    r.update(tech_tps=tps, logic_tps=tps, vram_gb=13.6, vram_total_gb=16.0, ctx_size=131072, agent_ttft_s=5.0,
             offload="none", status="ok")
    for k, p in (("mmlu_pro", mmlu), ("humaneval", 90.0), ("toolcall", tools)):
        r.update({f"eval_{k}_pct": p, f"eval_{k}_n": n, f"eval_{k}_rows": n, f"eval_{k}_sec": 20.0,
                  f"eval_{k}_err": 0, f"eval_{k}_fallback": 0})
    for l, p in lc.items():
        r[f"longctx_{l}_pct"] = p
        if lc_n:
            r[f"longctx_{l}_n"] = lc_n
    return r


def _field(rows):
    full = {"64k": 100.0, "90k": 100.0, "128k": 100.0}
    return [_row("A-35B-A3B-Q4_K_M", full, mmlu=96.0), _row("B-35B-A3B-Q4_K_M", full, mmlu=88.0),
            _row("C-35B-A3B-Q4_K_M", full, mmlu=86.0), _row("D-35B-A3B-Q4_K_M", full, mmlu=70.0)][:rows]


def test_ties_never_change_a_score(cfg):
    rows = _field(4)
    plain = copy.deepcopy(rows)
    finalize(rows, cfg)
    finalize(plain, cfg, ties=False)
    for a, b in zip(rows, plain):
        extra = {k for k in a if a.get(k) != b.get(k)}
        assert extra <= {"agent_miss_cost", "agent_tie_with"}, extra
        assert a["score_agent"] == b["score_agent"] and a["rank_state"] == b["rank_state"]


def test_cost_is_measured_with_the_runs_own_settings(cfg):
    rows = _field(3)
    finalize(rows, cfg)
    base = one_miss_cost(rows, cfg)
    assert set(base) == {r["model"] for r in rows}
    many = [_row(r["model"], {"64k": 100.0, "90k": 100.0, "128k": 100.0}, mmlu=r["eval_mmlu_pro_pct"], lc_n=64)
            for r in rows]
    finalize(many, cfg)
    more = one_miss_cost(many, cfg)
    # with 64 retrievals per length one miss weighs an eighth of what it does with 8: never costs more
    for m, (c, dropped) in base.items():
        assert not dropped and more[m][0] <= c + 1e-9
    assert any(more[m][0] < c for m, (c, _) in base.items() if c > 0)


def _scored(monkeypatch, cfg, scores_costs):
    rows = []
    for name, sc, _ in scores_costs:
        r = blank(name)
        r.update(status="ok", score_agent=sc, rank_state="ranked")
        rows.append(r)
    costs = {name: c for name, _, c in scores_costs}
    monkeypatch.setattr(scoring, "one_miss_cost", lambda results, cfg: {m: (c, c is None) for m, c in costs.items()})
    scoring._fill_ties(rows, cfg)
    return rows


def test_adjacent_pairs(cfg, monkeypatch):
    rows = _scored(monkeypatch, cfg, [("a", 90.0, 3.0), ("b", 88.0, 1.0), ("c", 86.5, 1.0), ("d", 85.0, 2.0),
                                      ("e", 78.0, None), ("f", 77.0, 0.5)])
    # a-b: 2.0 < max(3, 1); b-c: 1.5 >= max(1, 1); c-d: 1.5 < max(1, 2); d-e: 7 >= 2; e-f: 1 >= 0.5
    assert {r["model"]: r["agent_tie_with"] for r in rows} == {"a": "b", "b": None, "c": "d", "d": None, "e": None,
                                                                 "f": None}
    assert rows[4]["agent_miss_cost"] is None                        # a miss that drops the score is not a distance
    lines = tie_lines(rows)
    assert "0.5-3.0 points" in lines[0] and "not transitive" in lines[0]
    assert lines[1].startswith("  #1 \u2248 #2  a 90.00 vs b 88.00  (gap 2.00 < 3.00)")
    assert lines[2].startswith("  #3 \u2248 #4  c 86.50 vs d 85.00") and len(lines) == 3


def test_ties_are_not_transitive(cfg, monkeypatch):
    """x ~ y and y ~ z, but x and z are 3 points apart with a one-miss cost of 2: x is NOT marked as tied with z."""
    rows = _scored(monkeypatch, cfg, [("x", 90.0, 2.0), ("y", 88.5, 2.0), ("z", 87.0, 2.0)])
    by = {r["model"]: r for r in rows}
    assert by["x"]["agent_tie_with"] == "y" and by["y"]["agent_tie_with"] == "z" and by["z"]["agent_tie_with"] is None
    assert all("x" not in line or "z 87" not in line for line in tie_lines(rows))     # no line joins x and z


def test_no_close_neighbours(cfg, monkeypatch):
    rows = _scored(monkeypatch, cfg, [("p", 90.0, 1.0), ("q", 80.0, 1.0)])
    assert tie_lines(rows) == ["Agent score ties: one more missed long-context retrieval costs a model 1.0-1.0 points "
                               "in this run; no two neighbours are that close."]


def test_a_miss_that_removes_the_score_is_not_a_tie_distance(cfg):
    # 6/8 at 64k, its only result: one more miss (5/8) fails 64k, so the model would lose its Agent score. (With 6/8
    # at 64k AND 90k the miss lands on 90k instead and the model stays ranked at 64k usable context: a real cost.)
    edge = _row("E-35B-A3B-Q4_K_M", {"64k": 75.0}, mmlu=92.0)
    rows = _field(2) + [edge]
    finalize(rows, cfg)
    assert edge["score_agent"] is not None
    assert one_miss_cost(rows, cfg)[edge["model"]] == (None, True)
    assert edge["agent_miss_cost"] is None


def test_no_long_context_no_ties(cfg):
    rows = [_row("A-35B-A3B-Q4_K_M", {}, mmlu=96.0), _row("B-35B-A3B-Q4_K_M", {}, mmlu=95.0)]
    finalize(rows, cfg)
    assert all(r["agent_miss_cost"] is None and r["agent_tie_with"] is None for r in rows)
    assert tie_lines(rows) == []


def test_tie_fields_round_trip_through_the_json(cfg):
    rows = _field(3)
    finalize(rows, cfg)
    back = rows_from_json({"models": [_model_entry(r) for r in rows]})
    for a, b in zip(rows, back):
        assert (a["agent_miss_cost"], a["agent_tie_with"]) == (b["agent_miss_cost"], b["agent_tie_with"])
