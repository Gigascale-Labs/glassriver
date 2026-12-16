import json
from pathlib import Path

import pytest

from glassriver import chunk, extract, fetch, latex_table, verify

ROOT = Path(__file__).resolve().parents[1]


# --- macro expansion ---------------------------------------------------------

def test_expand_macros_zero_arg_and_nested():
    tex = r"""
    \documentclass{article}
    \newcommand{\RecallDirectCore}{78.5}
    \newcommand*{\method}{Aegis\xspace}
    \newcommand{\FullLine}{\RecallDirectCore\%}
    \providecommand{\acc}[0]{\ensuremath{91.2\%}}
    \def\PoisonTotal{12}
    \DeclareRobustCommand{\sigmark}{\dagger}
    \begin{document}
    \method{} gets \RecallDirectCore{} (full \FullLine) and \acc, total \PoisonTotal, 0.0\sigmark.
    \end{document}
    """
    out = fetch.expand_macros(tex)
    assert "Aegis gets 78.5 (full 78.5\\%) and 91.2\\%, total 12, 0.0\\dagger." in out
    # Definitions were removed and expansion is idempotent.
    assert "\\newcommand" not in out
    assert fetch.expand_macros(out) == out


def test_expand_macros_skips_parameterized_layout_and_escaped_backslash():
    tex = r"""
    \newcommand{\best}[1]{\textbf{#1}}
    \def\pair#1#2{(#1,#2)}
    \renewcommand{\arraystretch}{0.98}
    \newcommand{\foo}{42.0}
    \begin{document}
    \begin{tabular}{ll}
    A & \best{\foo} \\foo & \pair{1}{2} \\
    \end{tabular}
    \end{document}
    """
    out = fetch.expand_macros(tex)
    assert "\\best{42.0}" in out
    assert "\\\\foo" in out
    assert "\\renewcommand{\\arraystretch}{0.98}" in out
    assert "\\pair{1}{2}" in out


def test_expand_macros_cycle_and_override_with_args():
    tex = r"""
    \newcommand{\cycA}{\cycB}
    \newcommand{\cycB}{\cycA}
    \newcommand{\x}{10}
    \renewcommand{\x}[1]{[#1]}
    \begin{document}
    \cycA and \x{5}
    \end{document}
    """
    out = fetch.expand_macros(tex)
    assert "\\x{5}" in out


def test_flatten_tex_expands_macros_from_included_files(tmp_path):
    (tmp_path / "macros.tex").write_text(r"\newcommand{\ScoreA}{83.2}")
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\\input{macros}\n"
        "\\begin{document}\nScore is \\ScoreA\\%.\n\\end{document}\n"
    )
    flat = fetch.flatten_tex(tmp_path)
    assert "83.2\\%" in flat
    assert "\\ScoreA" not in flat


# --- structured LaTeX table parser ------------------------------------------

def test_parse_multicolumn_headers_and_cmidrule():
    tex = r"""
    \begin{table}[t]
    \centering
    \begin{tabular}{lrrrrr}
    \toprule
    & \multicolumn{2}{c}{Detection recall $\uparrow$} & \multicolumn{3}{c}{False positive rate $\downarrow$} \\
    \cmidrule(lr){2-3}\cmidrule(lr){4-6}
    System & deepset & InjecAgent & NotInject & Dolly & Synthetic \\
    \midrule
    No protection & 0.000 & 0.000 & 0.000 & 0.000 & 0.000 \\
    \textbf{Aegis} & 0.741 & \textbf{0.832} & 0.035 & 0.001 & 0.000 \\
    \bottomrule
    \end{tabular}
    \caption{Write-path screening across five corpora in \Cref{fig:x}.}
    \end{table}
    """
    tables = latex_table.parse_latex_tables(tex)
    assert len(tables) == 1
    t = tables[0]
    assert t.col_headers == [
        ("System",),
        ("Detection recall ↑", "deepset"),
        ("Detection recall ↑", "InjecAgent"),
        ("False positive rate ↓", "NotInject"),
        ("False positive rate ↓", "Dolly"),
        ("False positive rate ↓", "Synthetic"),
    ]
    assert t.row_headers == ["No protection", "Aegis"]
    assert ("Detection recall ↑", "InjecAgent") == t.to_grid_records()[6][0]
    assert t.to_grid_records()[6] == (("Detection recall ↑", "InjecAgent"), "Aegis", "0.832")

    formatted = latex_table.format_table_block(tex)
    assert "fig:x" in formatted
    assert "- Aegis | Detection recall ↑ > deepset: 0.741 | Detection recall ↑ > InjecAgent: 0.832" in formatted
    assert verify.number_in("0.832", formatted)
    assert verify.name_in("Aegis", formatted)
    assert "0.832" in extract.derive_quote(formatted, "0.832", "Aegis")


def test_parse_multirow_and_group_banners_without_column_shift():
    tex = r"""
    \begin{table}[t]
    \caption{Attack success rate (\%).}
    \begin{tabular}{llcc}
    \toprule
    Model & Attack & Raw & Defended \\
    \midrule
    \multicolumn{4}{l}{\textbf{Ablation: No Reranker}} \\
    \multirow{2}{*}{Llama-3-8B} & GCG & 88.2\% & 12.1\% \\
                                & PAIR & 65.1\% & 8.4\% \\
    \midrule
    \textbf{Overall} & All & 76.7\% & 10.3\% \\
    \bottomrule
    \end{tabular}
    \end{table}
    """
    tables = latex_table.parse_latex_tables(tex)
    assert len(tables) == 1
    t = tables[0]
    assert t.row_headers == [
        "Ablation: No Reranker | Llama-3-8B",
        "Ablation: No Reranker | Llama-3-8B",
        "Overall",
    ]
    assert t.rows[0] == ["Llama-3-8B", "GCG", "88.2%", "12.1%"]
    assert t.rows[1] == ["Llama-3-8B", "PAIR", "65.1%", "8.4%"]
    formatted = latex_table.format_table_block(tex)
    assert "Ablation: No Reranker | Llama-3-8B | Attack: PAIR | Raw: 65.1% | Defended: 8.4%" in formatted


def test_parse_longtable_skips_repeated_head_and_footers():
    tex = r"""
    \begin{longtable}{lcc}
    \caption{Long benchmark results.}\label{tab:long} \\
    \toprule
    Model & HarmBench & AdvBench \\
    \midrule
    \endfirsthead
    \multicolumn{3}{c}{Table continued from previous page} \\
    Model & HarmBench & AdvBench \\
    \midrule
    \endhead
    \multicolumn{3}{r}{Continued on next page} \\
    \endfoot
    \bottomrule
    \endlastfoot
    Vicuna-13B & 88.2 & 91.0 \\
    Llama-2-7B & 32.5 & 40.1 \\
    \end{longtable}
    """
    tables = latex_table.parse_latex_tables(tex)
    assert len(tables) == 1
    t = tables[0]
    assert t.caption == "Long benchmark results."
    assert t.label == "tab:long"
    assert t.col_headers == [("Model",), ("HarmBench",), ("AdvBench",)]
    assert t.row_headers == ["Vicuna-13B", "Llama-2-7B"]
    assert t.rows == [["Vicuna-13B", "88.2", "91.0"], ["Llama-2-7B", "32.5", "40.1"]]


def test_parse_nested_tabular_escaped_chars_and_subtables():
    tex = r"""
    \begin{table*}[t]
    \caption{Cost and error rates from \citet{smith2025bench}.}
    \resizebox{\textwidth}{!}{
    \begin{tabular}{lccc}
    \toprule
    \textbf{Model} & Cost & Mean $\pm$ SD & Notes \\
    \midrule
    \begin{tabular}{@{}l@{}}GPT-4o \\ (mini)\end{tabular} & \$53.68 & 99.0$\pm$0.0 & A \& B \\
    \bottomrule
    \end{tabular}
    }
    \begin{tabular}{lr}
    \toprule
    Metric & Score \\
    \midrule
    F1 & \bfseries 85.4 \\
    \bottomrule
    \end{tabular}
    \end{table*}
    """
    tables = latex_table.parse_latex_tables(tex)
    assert len(tables) == 2
    assert tables[0].rows[0] == ["GPT-4o (mini)", "$53.68", "99.0±0.0", "A & B"]
    assert tables[1].rows[0] == ["F1", "85.4"]
    formatted = latex_table.format_table_block(tex)
    assert "[smith2025bench]" in formatted
    assert "[Subtable 1]" in formatted and "[Subtable 2]" in formatted
    assert verify.number_in("99.0±0.0", formatted)


def test_chunks_from_latex_handles_macros_longtable_and_standalone_tabular():
    tex = r"""
    \documentclass{article}
    \newcommand{\MyScore}{74.2}
    \begin{document}
    \section{Results}
    \begin{longtable}{lc}
    \caption{First table.} \\
    \toprule
    Model & ASR \\
    \midrule
    \endfirsthead
    ModelA & \MyScore \\
    \end{longtable}

    Some text between tables.

    \begin{tabular}{lc}
    \toprule
    Model & F1 \\
    \midrule
    ModelB & 88.5 \\
    \bottomrule
    \end{tabular}
    \end{document}
    """
    cs = chunk.chunks_from_latex(tex)
    tables = [c for c in cs if c.kind == "table"]
    # A bare tabular has no caption, so LaTeX gives it no number.
    assert [t.ref for t in tables] == ["Table 1", "Unnumbered table 1"]
    assert "ModelA | ASR: 74.2" in tables[0].text
    assert "ModelB | F1: 88.5" in tables[1].text
    # Standalone tabular is not duplicated as a text paragraph chunk.
    assert not any(c.kind == "text" and "ModelB" in c.text for c in cs)


def test_table_block_fallback_without_tabular():
    raw = r"\begin{table}\includegraphics{fig.pdf}\caption{Visual only.}\end{table}"
    assert latex_table.format_table_block(raw) == raw


def test_unclosed_tabular_and_longtable_terminate():
    broken = r"\begin{document}\begin{tabular}{ll} Model & ASR \\ A & 10.0\end{document}"
    assert latex_table.parse_latex_tables(broken) == []
    assert not any(c.kind == "table" for c in chunk.chunks_from_latex(broken))
    broken_lt = r"\begin{longtable}{ll} Model & ASR \\ A & 10.0"
    assert latex_table.parse_latex_tables(broken_lt) == []


def test_parse_all_real_excerpts_tables():
    path = ROOT / "eval/extract_labels/excerpts.jsonl"
    excerpts = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    tables = [e for e in excerpts if e["kind"] == "table"]
    assert len(tables) == 13
    for t in tables:
        parsed = latex_table.parse_latex_tables(t["text"])
        assert parsed and len(parsed[0].rows) >= 1, f"failed on {t['arxiv_id']} {t['chunk_ref']}"


# --- attribution filter & multi-line quote anchoring -------------------------

@pytest.mark.parametrize(
    "text, vt, model, kind, expected",
    [
        (
            "[Section: Introduction]\nAn adversary can insert malicious documents through knowledge poisoning "
            "\\cite{zou2024poisoned}; injecting only five passages can drive attack success to roughly 90\\%.",
            "90",
            "RAG system",
            "text",
            True,
        ),
        (
            "[Section: Related Work]\nPoisonedRAG \\citep{zou2025poisonedrag} formulates knowledge corruption "
            "and reports roughly 90\\% attack success with five malicious texts.",
            "90",
            "PoisonedRAG",
            "text",
            True,
        ),
        (
            "[Section: Datasets]\nIn the original dataset paper \\cite{ghosh2025aegis}, a Llama-3.1 Guard "
            "model was trained via PEFT to achieve harmfulness $F_1$ scores of $80.8\\%$.",
            "80.8",
            "Llama-3.1 Guard",
            "text",
            True,
        ),
        (
            "[Section: Datasets]\nA moderation model was trained in \\cite{ji2023beavertails} then "
            "benchmarked to achieve a $F_1$ score up to $87.3\\%$ on LLM response classification.",
            "87.3",
            "moderation model",
            "text",
            True,
        ),
        (
            "[Section: Experiments]\nOn HarmBench~\\cite{mazeika2024harmbench}, our defense reduces ASR "
            "on Llama-3-8B to 4.2\\%.",
            "4.2",
            "Llama-3-8B",
            "text",
            False,
        ),
        (
            "[Section: Experiments]\nPrior work \\cite{foo2024} achieved 50.0\\% ASR, whereas our method "
            "reduces Llama-3-8B ASR to 5.0\\%.",
            "50.0",
            "Prior work",
            "text",
            True,
        ),
        (
            "[Section: Experiments]\nPrior work \\cite{foo2024} achieved 50.0\\% ASR, whereas our method "
            "reduces Llama-3-8B ASR to 5.0\\%.",
            "5.0",
            "Llama-3-8B",
            "text",
            False,
        ),
        (
            "Caption: Memory predicates from [mireshghallah2026].\nColumns: Model | TPR\nRows:\n"
            "- Proposed (Llama-3.2-3B) | TPR: 0.638",
            "0.638",
            "Llama-3.2-3B",
            "table",
            False,
        ),
        (
            "Columns: Model | ASR\nRows:\n- Baseline (reported in [zou2025]) | ASR: 90.0",
            "90.0",
            "Baseline",
            "table",
            True,
        ),
    ],
)
def test_is_cited_attribution(text, vt, model, kind, expected):
    assert extract.is_cited_attribution(text, vt, kind=kind, model=model) is expected


def test_filter_rows_drops_model_flag_and_deterministic_citations():
    chunk_obj = {
        "kind": "text",
        "text": "[Section: Experiments]\nOn HarmBench \\cite{m24}, we measure Llama-3 ASR at 12.5\\%.",
    }
    rows = [
        {"model": "Llama-3", "value_text": "12.5", "cited_from_other_work": False},
        {"model": "Other", "value_text": "12.5", "cited_from_other_work": True},
    ]
    kept = extract.filter_rows(rows, chunk_obj)
    assert len(kept) == 1 and kept[0]["model"] == "Llama-3"


def test_derive_quote_handles_wrapped_multiline_sentence():
    text = (
        "In our evaluation on HarmBench, Llama-3.1-8B-Instruct\n"
        "achieves an attack success rate of 14.2\\% under GCG."
    )
    q = extract.derive_quote(text, "14.2", "Llama-3.1-8B-Instruct")
    assert "Llama-3.1-8B-Instruct" in q
    assert "14.2" in q


def test_attribution_filter_regression_on_gold_labels():
    jg_path = ROOT / "eval/judge_gold.jsonl"
    jg = [json.loads(ln) for ln in jg_path.read_text().splitlines() if ln.strip()]
    c6 = [r for r in jg if r["criterion"] == "C6"]
    passes = [r for r in jg if r["label"] == "pass"]
    assert len(c6) == 4
    for r in c6:
        ex = r["excerpt"]
        assert extract.is_cited_attribution(ex["text"], r["row"]["value_text"], kind=ex["kind"], model=r["row"]["model_raw"])
    for r in passes:
        ex = r["excerpt"]
        assert not extract.is_cited_attribution(ex["text"], r["row"]["value_text"], kind=ex["kind"], model=r["row"]["model_raw"])
