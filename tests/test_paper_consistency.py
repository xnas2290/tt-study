"""Regression checks tying the released logs/outputs to the paper's reported numbers.

These tests read the committed artifacts (results/, out/, paper/) and fail if a
number, table entry, or macro drifts from the canonical preview-9 paper values.
"""
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
RESULTS = ROOT / "results"
PAPER = ROOT / "paper"


def _summary(model, method):
    df = pd.read_csv(OUT / "router_summary_lam0.05.csv")
    row = df[(df["model"] == model) & (df["method"] == method)]
    assert len(row) == 1, (model, method)
    return row.iloc[0]


def test_released_logs_inventory_and_alignment():
    data_logs = [p for p in RESULTS.glob("*/*/*.jsonl") if not p.name.endswith(".time.jsonl")]
    time_logs = list(RESULTS.glob("*/*/*.time.jsonl"))
    assert len(data_logs) == 82
    assert len(time_logs) == 82
    total_rows = 0
    seen = {}
    for p in sorted(data_logs):
        model, cond, lang = p.parent.parent.name, p.parent.name, p.stem
        rows = [json.loads(line) for line in p.open(encoding="utf-8") if line.strip()]
        assert len(rows) == 900, p
        assert all(r["perm"] == [0, 1, 2, 3] for r in rows), p
        id_gold = {r["id"]: r["gold"] for r in rows}
        if model not in seen:
            seen[model] = id_gold
        assert id_gold == seen[model], p
        total_rows += len(rows)
    assert total_rows == 73800


def test_tie_diagnostics_match_paper():
    df = pd.read_csv(OUT / "tie_diagnostics.csv").set_index("scope")
    assert int(df.loc["overall", "rows"]) == 73800
    assert int(df.loc["overall", "ties"]) == 314
    assert int(df.loc["overall", "ties_D"]) == 293
    assert int(df.loc["overall", "ties_TT"]) == 21
    expected = {
        "qwen3-1.7b": (20700, 36, 0.000),
        "qwen3-4b": (20700, 15, 0.030),
        "qwen3-8b-4bit": (10800, 137, 0.071),
        "llama3.2-3b": (10800, 102, 0.040),
        "gemma3-4b": (10800, 24, -0.010),
    }
    max_abs = 0.0
    for m, (rows, ties, delta) in expected.items():
        assert int(df.loc[m, "rows"]) == rows
        assert int(df.loc[m, "ties"]) == ties
        assert df.loc[m, "direct_macro_delta_pts"] == pytest.approx(delta, abs=0.001)
        max_abs = max(max_abs, abs(df.loc[m, "direct_macro_delta_pts"]))
    assert max_abs == pytest.approx(0.07070707, abs=1e-5)
    assert max_abs < 0.1


def test_tier_and_gee_numbers_match_paper():
    tier = pd.read_csv(OUT / "tier_D_vs_TT.csv")
    expected = {
        ("qwen3-1.7b", "H"): (67.3, 62.1, -5.1),
        ("qwen3-1.7b", "M"): (52.2, 57.2, 5.0),
        ("qwen3-1.7b", "L"): (32.4, 45.8, 13.4),
        ("qwen3-1.7b", "ALL"): (47.3, 53.4, 6.1),
        ("qwen3-4b", "H"): (84.8, 75.9, -9.0),
        ("qwen3-4b", "M"): (76.0, 72.0, -4.1),
        ("qwen3-4b", "L"): (46.9, 55.8, 8.8),
        ("qwen3-4b", "ALL"): (65.2, 65.7, 0.5),
    }
    for (m, t), (d, tt, delta) in expected.items():
        r = tier[(tier.model == m) & (tier.tier == t)].iloc[0]
        assert round(r.acc_D, 1) == pytest.approx(d, abs=0.051)
        assert round(r.acc_TT, 1) == pytest.approx(tt, abs=0.051)
        assert round(r.delta, 1) == pytest.approx(delta, abs=0.051)
    # headline fix/reg counts from Table II
    r = tier[(tier.model == "qwen3-1.7b") & (tier.tier == "H")].iloc[0]
    assert (int(r.fix), int(r.reg)) == (283, 422)
    r = tier[(tier.model == "qwen3-4b") & (tier.tier == "ALL")].iloc[0]
    assert (int(r.fix), int(r.reg)) == (1395, 1350)
    # 4B macro CI includes zero, 1.7B does not
    assert not bool(tier[(tier.model == "qwen3-4b") & (tier.tier == "ALL")].iloc[0].sig_ci95_excl0)
    assert bool(tier[(tier.model == "qwen3-1.7b") & (tier.tier == "ALL")].iloc[0].sig_ci95_excl0)

    gee = pd.read_csv(OUT / "gee_odds_ratios.csv")
    for m, t, orv in [("qwen3-1.7b", "H", 0.80), ("qwen3-1.7b", "M", 1.23),
                      ("qwen3-1.7b", "L", 1.79), ("qwen3-1.7b", "ALL", 1.29),
                      ("qwen3-4b", "H", 0.56), ("qwen3-4b", "M", 0.81),
                      ("qwen3-4b", "L", 1.46), ("qwen3-4b", "ALL", 1.02)]:
        r = gee[(gee.model == m) & (gee.tier == t)].iloc[0]
        assert round(r.OR, 2) == pytest.approx(orv, abs=0.006)


def test_holm_signflip_calls_match_paper():
    sf = pd.read_csv(OUT / "signflip_holm.csv")
    for m in ("qwen3-1.7b", "qwen3-4b"):
        sub = sf[sf.model == m].set_index("lang")
        assert len(sub) == 11
        assert (sub["signflip_p_holm"] < 0.05).sum() > 0
    b = sf[sf.model == "qwen3-4b"].set_index("lang")
    assert set(b.index[b.sig_holm_TT_better]) == {"swh_Latn", "amh_Ethi", "yor_Latn"}
    assert set(b.index[b.sig_holm_D_better]) == {"fra_Latn", "zho_Hans", "rus_Cyrl", "arb_Arab"}
    assert b.loc["hin_Deva", "sig_holm_TT_better"] == False  # noqa: E712
    a = sf[sf.model == "qwen3-1.7b"].set_index("lang")
    assert set(a.index[a.sig_holm_TT_better]) == {
        "hin_Deva", "ary_Arab", "swh_Latn", "yor_Latn", "amh_Ethi", "ben_Beng"}
    assert set(a.index[a.sig_holm_D_better]) == {"fra_Latn", "zho_Hans"}


def test_router_table_iv_values_match_paper():
    # (method, accuracy, rate, tokens) for both TT models, as printed in Table IV
    expected = {
        "qwen3-1.7b": {
            "always_D": (47.3, 0.0, 405),
            "always_TT": (53.4, 100.0, 196),
            "random_same_rate": (51.7, 62.4, 274),
            "low_tier_static": (53.4, 45.5, 272),
            "language_lolo": (51.8, 45.5, 493),
            "margin_pd": (53.9, 62.4, 526),
            "best_static_label_informed": (54.8, 72.7, 214),
            "oracle": (67.3, 20.0, 444),
        },
        "qwen3-4b": {
            "always_D": (65.2, 0.0, 401),
            "always_TT": (65.7, 100.0, 194),
            "random_same_rate": (67.2, 35.9, 327),
            "low_tier_static": (69.2, 45.5, 269),
            "language_lolo": (67.2, 27.3, 453),
            "margin_pd": (69.8, 35.9, 470),
            "best_static_label_informed": (69.8, 27.3, 330),
            "oracle": (79.3, 14.1, 428),
        },
    }
    for m, rows in expected.items():
        for method, (acc, rate, tok) in rows.items():
            r = _summary(m, method)
            assert round(r.acc, 1) == pytest.approx(acc, abs=0.051), (m, method, r.acc)
            assert round(r.rate, 1) == pytest.approx(rate, abs=0.051), (m, method, r.rate)
            # tokens are rounded to whole units in the paper
            assert int(round(r.tokens_per_item)) == tok, (m, method, r.tokens_per_item)


def test_router_cis_protocol_and_fold_sensitivity_match_paper():
    b_fix = _summary("qwen3-4b", "margin_pd_fixed_threshold")
    assert (round(b_fix.acc_lo, 1), round(b_fix.acc_hi, 1)) == (68.1, 71.6)
    b_nest = _summary("qwen3-4b", "margin_pd")
    assert (round(b_nest.acc_lo, 1), round(b_nest.acc_hi, 1)) == (67.8, 71.7)
    a_fix = _summary("qwen3-1.7b", "margin_pd_fixed_threshold")
    assert (round(a_fix.acc_lo, 1), round(a_fix.acc_hi, 1)) == (52.1, 55.8)
    a_nest = _summary("qwen3-1.7b", "margin_pd")
    assert (round(a_nest.acc_lo, 1), round(a_nest.acc_hi, 1)) == (51.9, 56.1)

    comp = pd.read_csv(OUT / "router_protocol_comparison.csv")
    for m, acc_lolo in [("qwen3-4b", 69.8), ("qwen3-1.7b", 54.3)]:
        r = comp[(comp.model == m) & (comp.protocol == "lolo_exact")].iloc[0]
        assert round(r.acc, 1) == pytest.approx(acc_lolo, abs=0.051)

    fold = pd.read_csv(OUT / "router_fold_sensitivity.csv").set_index("model")
    assert int(fold.loc["qwen3-4b", "n_partitions"]) == 20
    assert round(fold.loc["qwen3-4b", "acc_min"], 1) == 69.8
    assert round(fold.loc["qwen3-4b", "acc_max"], 1) == 69.9
    assert round(fold.loc["qwen3-1.7b", "acc_min"], 1) == 53.8
    assert round(fold.loc["qwen3-1.7b", "acc_max"], 1) == 54.3

    sweep = pd.read_csv(OUT / "router_lambda_sweep.csv")
    for lam, acc, rate in [(0.10, 68.5, 25.0), (0.20, 66.4, 6.9)]:
        r = sweep[(sweep.model == "qwen3-4b") & (sweep.lam == lam) & (sweep.method == "margin_pd")].iloc[0]
        assert round(r.acc, 1) == pytest.approx(acc, abs=0.051)
        assert round(r.rate, 1) == pytest.approx(rate, abs=0.11)


def test_workload_and_cost_numbers_match_paper():
    work = pd.read_csv(OUT / "router_workload.csv")
    def wl(m, scope):
        return work[(work.model == m) & (work.scope == scope)].iloc[0]
    b = wl("qwen3-4b", "__macro__")
    assert int(b["items"]) == 3552 and int(b["passages"]) == 2661
    assert round(b.item_rate, 1) == pytest.approx(35.9, abs=0.011)
    assert round(b.passage_rate, 1) == pytest.approx(49.6, abs=0.011)
    by = wl("qwen3-4b", "yor_Latn")
    assert (round(by.item_rate), round(by.passage_rate)) == (86, 96)
    a = wl("qwen3-1.7b", "__macro__")
    assert (round(a.item_rate), round(a.passage_rate)) == (62, 78)
    ay = wl("qwen3-1.7b", "yor_Latn")
    assert (round(ay.item_rate), round(ay.passage_rate)) == (91, 97)

    cost = pd.read_csv(OUT / "router_cost.csv").set_index("model")
    b = cost.loc["qwen3-4b"]
    assert round(b.tok_D) == 401 and round(b.tok_TT) == 194 and round(b.tok_router_item) == 470
    assert round(b.tok_saved_TT_vs_D) == 207
    assert round(b.tok_router_rel_to_D_pct) == 17
    assert round(b.breakeven_c_if_router_nllb_is_item_blocks) == 432
    assert round(b.breakeven_c_if_router_nllb_is_passages) == 549
    assert round(b.tok_random_macro_mix) == 327
    assert round(b.tok_random_per_language_mix) == 311
    assert b.tok_random_macro_mix == pytest.approx(
        (1 - b.rate_item / 100) * b.tok_D + (b.rate_item / 100) * b.tok_TT, abs=1e-9)

    a = cost.loc["qwen3-1.7b"]
    assert round(a.tok_D) == 405 and round(a.tok_TT) == 196 and round(a.tok_router_item) == 526
    assert round(a.tok_random_macro_mix) == 274
    assert round(a.tok_random_per_language_mix) == 271
    assert round(a.tok_router_rel_to_D_pct) == 30
    assert round(a.breakeven_c_if_router_nllb_is_item_blocks) == 881
    assert round(a.breakeven_c_if_router_nllb_is_passages) == 1497

    cl = pd.read_csv(OUT / "cost_by_language.csv")
    for lang, saved in [("ben_Beng", 563), ("hin_Deva", 473), ("amh_Ethi", 430),
                        ("swh_Latn", 134), ("zho_Hans", 11)]:
        r = cl[(cl.model == "qwen3-4b") & (cl.lang == lang)].iloc[0]
        assert round(r.tokens_saved_TT_vs_D) == saved


def test_letter_bias_gold_distribution_and_runtime_nllb():
    gold = pd.read_csv(OUT / "gold_letter_distribution.csv").set_index("letter")
    assert [round(gold.loc[L, "share_pct"], 1) for L in "ABCD"] == [22.9, 27.9, 27.3, 21.9]
    assert gold["is_max"].idxmax() == "B"

    rt = pd.read_csv(OUT / "runtime_throughput_summary.csv")
    assert rt["tps_max_over_min"].max() == pytest.approx(1.64086, abs=1e-4)
    assert round(rt["tps_max_over_min"].max(), 1) == 1.6

    nllb = pd.read_csv(OUT / "nllb_timing_recorded.csv")
    assert len(nllb) == 11
    assert (nllb["n"] == 900).all()
    assert nllb["sec"].sum() == pytest.approx(1157.977, abs=0.01)
    assert nllb["sec"].min() == pytest.approx(96.9068, abs=0.01)
    assert nllb["sec"].max() == pytest.approx(115.8723, abs=0.01)
    assert len(list((ROOT / "cache" / "tt").glob("*.time.json"))) == 11

    dial = pd.read_csv(OUT / "dialect_moroccan_arabic.csv").set_index("model")
    assert round(dial.loc["qwen3-4b", "D_arb_minus_ary"], 1) == 28.3
    assert round(dial.loc["qwen3-4b", "TT_arb_minus_ary"], 1) == 23.2
    assert dial["D_ary"].idxmax() == "qwen3-8b-4bit"

    letter = pd.read_csv(OUT / "letter_diagnostics.csv")
    for m in ("qwen3-1.7b", "qwen3-4b"):
        row = letter[(letter.model == m) & (letter.tier == "L") & (letter.letter == "BALANCED")].iloc[0]
        if m == "qwen3-4b":
            assert round(row.acc_D, 1) == 47.4
            assert round(row.delta, 1) == 8.9
        else:
            assert round(row.acc_D, 1) == 33.9
            assert round(row.delta, 1) == 12.8


def test_paper_macros_exist_and_match_values():
    tex = (PAPER / "paper.tex").read_text(encoding="utf-8").split(r"\begin{document}", 1)[1]
    table_tex = "".join(Path(p).read_text(encoding="utf-8") for p in glob.glob(str(PAPER / "tables" / "*.tex")))
    numbers = (PAPER / "numbers.tex").read_text(encoding="utf-8")
    macros = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}", numbers))
    used = set(re.findall(r"\\(n[A-Za-z]+)", tex + table_tex))
    assert used <= set(macros), sorted(used - set(macros))[:20]

    nums_json = json.loads((PAPER / "analysis" / "numbers.json").read_text(encoding="utf-8"))
    assert len(nums_json) == len(macros)
    for key, val in nums_json.items():
        assert macros[key] == val, (key, macros[key], val)

    expected = {
        "nQaDAll": "47.3", "nQbDAll": "65.2",
        "nQbRtAcc": "69.8", "nQbRtLo": "67.8", "nQbRtHi": "71.7",
        "nQbRtLoFix": "68.1", "nQbRtHiFix": "71.6",
        "nQbRtAccLolo": "69.8", "nQaRtAcc": "53.9", "nQaRtAccLolo": "54.3",
        "nQbRtRate": "36", "nQaRtRate": "62",
        "nQbTokD": "401", "nQbTokTT": "194", "nQbTokRt": "470", "nQbTokRtRel": "17",
        "nQaTokD": "405", "nQaTokTT": "196", "nQaTokRt": "526",
        "nQbPassRate": "50", "nBreakEvenRtItem": "432", "nBreakEvenRtPass": "549",
        "nSaveAmh": "430", "nSaveSwh": "134", "nSaveMacro": "207",
        "nQbFoldAccMin": "69.8", "nQbFoldAccMax": "69.9",
        "nQbStAcc": "69.2", "nQbHsAcc": "69.8", "nQbLgAcc": "67.2",
        "nQbOrAcc": "79.3", "nQbOrRate": "14", "nQaOrAcc": "67.3",
        "nGoldA": "22.9", "nGoldB": "27.9", "nGoldC": "27.3", "nGoldD": "21.9",
        "nTieRows": "73{,}800", "nTieCount": "314", "nTieMaxDelta": "0.07",
        "nTputRatio": "1.6",
    }
    for key, val in expected.items():
        assert macros[key] == val, (key, macros[key], val)
