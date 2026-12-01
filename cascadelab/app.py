"""Gradio workflow for interactive LLM cascade optimization."""

import html
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
import plotly.graph_objects as go

from engine import MODEL_NAMES, OBJECTIVES, OPTIMIZERS, example_data, read_csv, run_optimizers


ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "work"
sys.path.insert(0, str(WORK))
NAMES = {"mmlu": "MMLU", "medmcqa": "MedMCQA", "triviaqa": "TriviaQA",
         "xsum": "XSum", "gsm8k": "GSM8K", "truthfulqa": "TruthfulQA"}
COLORS = {"Rational Tuning": "#207c67", "HEBO": "#5e50a2", "Grid Search": "#a95b2b"}
REPORT_URL = "https://github.com/KaiDecker/rational-tuning-table8/blob/main/work/table8_results.md"
EXPORTS = Path(gr.utils.get_upload_folder()) / "cascadelab-exports"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def configure_source(path, source):
    try:
        data = example_data() if source == "Synthetic example" else read_csv(path) if path else None
    except (ValueError, OSError, TypeError) as error:
        raise gr.Error(str(error)) from None
    names = list(data[0]) if data else []
    total = len(data[1]) if data else 30
    costs = ", ".join(str(4 ** i) for i in range(len(names)))
    return gr.update(choices=names, value=names), gr.update(maximum=total, value=min(30, total)), costs


def optimize(source, path, cascade, costs, count, seed, weight, methods, objective=OBJECTIVES[0],
             limit=4., search_order=True, calibrate=False, progress=gr.Progress()):
    try:
        if source == "Upload CSV" and not path:
            raise ValueError("Upload the train/test CSV first.")
        data = example_data() if source == "Synthetic example" else read_csv(path)
        prices = [float(item) for item in costs.split(",")]
        curves, rows, config = run_optimizers(
            data, cascade, prices, count, seed, weight, methods,
            lambda value, label: progress(value, desc=label), objective=objective,
            limit=limit, search_order=search_order, calibrate=calibrate)
    except (ValueError, RuntimeError, TypeError, OSError, OverflowError) as error:
        raise gr.Error(str(error)) from None
    figure = go.Figure()
    for method, (curve, (cost, error)) in curves.items():
        figure.add_scatter(x=curve[:, 0], y=100 * curve[:, 1], mode="lines+markers", name=method,
                           line={"color": COLORS[method], "width": 2})
        figure.add_scatter(x=[cost], y=[100 * error], mode="markers", name=method, showlegend=False,
                           marker={"color": COLORS[method], "symbol": "diamond-open", "size": 14, "line": {"width": 2}},
                           hovertemplate="Selected policy<br>Cost %{x:.3f}<br>Error %{y:.2f}%<extra></extra>")
    if objective == OBJECTIVES[0]:
        figure.add_vline(x=limit, line_dash="dot", annotation_text="Cost budget")
    elif objective == OBJECTIVES[1]:
        figure.add_hline(y=limit, line_dash="dot", annotation_text="Error target")
    figure.update_layout(template="plotly_white", xaxis_title="Mean cost per query (your units)",
                         yaxis_title="Held-out error (%)", margin=dict(l=58, r=24, b=52, t=25),
                         legend=dict(orientation="h", y=1.06), height=380)
    best = next(row for row in config["policies"] if row["method"] == config["recommended_method"])
    order = " → ".join(model["name"] for model in config["models"])
    order = html.escape(order).replace("`", "&#96;")
    thresholds = ", ".join(f"{value:.4f}" for value in best["thresholds"])
    status = (f"**{best['method']} · {order}**\n\n"
              f"Thresholds `{thresholds}`. Held-out mean cost **{best['test_mean_cost']:.4g}** and error "
              f"**{100 * best['test_error']:.2f}%** across {config['test_rows']} rows.")
    if not config["training_target_met"]:
        status += "\n\nThe target was outside the policies found on the training draw. Showing the closest available policy."
    elif ((objective == OBJECTIVES[0] and best["test_mean_cost"] > limit + 1e-12)
          or (objective == OBJECTIVES[1] and 100 * best["test_error"] > limit + 1e-12)):
        status += "\n\nThe training estimate met the target. The held-out measurement exceeded it."
    EXPORTS.mkdir(parents=True, exist_ok=True)
    for previous in EXPORTS.glob("*-cascade.json"):
        if previous.stat().st_mtime < time() - 3600:
            previous.unlink(missing_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", suffix="-cascade.json", dir=EXPORTS, delete=False) as file:
        json.dump(config, file, indent=2, allow_nan=False)
    return figure, rows, status, file.name


def reproduction_rows():
    core = load_json(WORK / "table8_replay_summary.json")
    intervals = load_json(WORK / "table8_intervals.json")["by_training_seed"]["2026"]
    rows = []
    for benchmark, name in NAMES.items():
        paper = core["paper"][benchmark]
        replay = core["benchmarks"][benchmark]["rt_vs_bo"]
        low, high = intervals[benchmark]["rt_vs_bo"]["mean_percent_change_ci95"]
        rows.append([name, f"{paper[3]:+.2f}%", f"{replay['mean_percent_change']:+.2f}%",
                     f"[{low:+.2f}%, {high:+.2f}%]", f"{paper[4]:.3g}", f"{replay['p_greater']:.3g}", replay["pairs"]])
    return rows


def statistics(benchmark, interval):
    name = next(key for key, value in NAMES.items() if value == benchmark)
    metric = "rt_vs_bo" if interval == "Shared test costs" else "fixed_endpoints_rt_vs_bo"
    interval_key = "rt_vs_bo" if metric == "rt_vs_bo" else "fixed_endpoints"
    intervals = load_json(WORK / "table8_intervals.json")["by_training_seed"]
    rows = []
    for seed in range(2026, 2030):
        source = (WORK / "table8_replay_summary.json" if seed == 2026 else
                  WORK / "table8-robustness" / f"seed-{seed}" / "summary.json")
        entry = load_json(source)["benchmarks"].get(name)
        if entry:
            result = entry[metric]
            low, high = intervals[str(seed)][name][interval_key]["mean_percent_change_ci95"]
            rows.append([seed, entry["n_train"], result["pairs"], f"{result['rt_mean']:.5f}",
                         f"{result['baseline_mean']:.5f}", f"{result['mean_percent_change']:+.2f}%",
                         f"[{low:+.2f}%, {high:+.2f}%]", f"{result['p_greater']:.4g}",
                         f"{result['p_two-sided']:.4g}"])
    return rows


CSS = """
.gradio-container {max-width: 1180px !important; margin: auto !important;}
.cascadelab-header {padding: 26px 0 14px;}
.cascadelab-header h1 {letter-spacing: -.04em; font-size: clamp(2.4rem, 5vw, 4rem); line-height: 1;}
.cascadelab-header p {max-width: 65ch; font-size: 1.05rem;}
"""

with gr.Blocks(title="Interactive LLM Cascade Optimization", delete_cache=(3600, 3600)) as demo:
    gr.Markdown("# Interactive LLM Cascade Optimization\nTune an LLM cascade, compare held-out cost and error, and inspect the Table 8 evidence.",
                elem_classes=["cascadelab-header"])
    with gr.Tab("Cascade Builder"):
        with gr.Row():
            source = gr.Radio(["Synthetic example", "Upload CSV"], label="Data", value="Synthetic example")
            upload = gr.File(label="Dataset", file_types=[".csv"], type="filepath", visible=False)
        gr.Markdown("Upload a CSV with a `split` column (`train` or `test`) and matched "
                    "`confidence_MODEL` and `correct_MODEL` columns for 2–4 models. Confidence values should "
                    "be in [0, 1]. Enable calibration to fit a mapping from scores to correctness on the training draw.")
        with gr.Row():
            cascade = gr.Dropdown(list(MODEL_NAMES), value=list(MODEL_NAMES), multiselect=True, label="Available models")
            costs = gr.Textbox(value="1, 4, 16", label="Costs in the displayed model order")
        with gr.Row():
            search_order = gr.Checkbox(value=True, label="Recommend routing order")
            calibrate = gr.Checkbox(value=False, label="Fit confidence calibration from training labels")
    with gr.Tab("Optimizer"):
        with gr.Row():
            count = gr.Slider(20, 120, value=30, step=1, label="Training examples")
            seed = gr.Number(value=2026, precision=0, label="Training seed")
        with gr.Row():
            objective = gr.Radio(list(OBJECTIVES), label="Decision objective", value=OBJECTIVES[0])
            limit = gr.Number(value=4., label="Maximum mean cost")
            weight = gr.Slider(0, 4, value=.5, step=.025, label="Normalized cost weight λ", visible=False)
        objective.change(lambda value: (
            gr.update(visible=value != OBJECTIVES[2], label="Maximum error (%)" if value == OBJECTIVES[1] else "Maximum mean cost"),
            gr.update(visible=value == OBJECTIVES[2])),
            objective, [limit, weight], queue=False)
        methods = gr.CheckboxGroup(list(OPTIMIZERS), value=list(OPTIMIZERS), label="Optimizers")
        gr.Markdown("**Interactive CPU mode.** RT uses a smaller integration grid. The Reproduction tab contains the archived Table 8 experiment. "
                    "Routing order and thresholds are selected from the training draw. Error and cost are then measured on held-out rows.")
        run = gr.Button("Tune cascade", variant="primary")
        status = gr.Markdown()
        download = gr.DownloadButton("Download policy JSON")
        figure = gr.Plot(label="Held-out cost and error")
        policy = gr.Dataframe(headers=["Method", "Train cost", "Train expected error (%)", "Test cost",
                                      "Test error (%)", "Test AUC", "Seconds", "Training target", "Search budget"],
                              datatype=["str", "number", "number", "number", "number", "number", "number", "str", "str"],
                              interactive=False)
    with gr.Tab("Reproduction"):
        gr.Markdown("## Table 8 and independent replay\n"
                    "The paper reported a significant RT advantage on all four designated benchmarks. "
                    f"The seed-2026 replay found zero. [Read the report]({REPORT_URL})")
        gr.Dataframe(value=reproduction_rows(), headers=["Benchmark", "Paper Δ AUC", "Replay Δ AUC",
                     "Replay descriptive 95% interval", "Paper p", "Replay p", "Valid pairs"], interactive=False)
    with gr.Tab("Statistical Analysis"):
        with gr.Row():
            benchmark = gr.Dropdown(list(NAMES.values()), value="MMLU", label="Benchmark")
            interval = gr.Radio(["Shared test costs", "Fixed endpoints"], value="Shared test costs", label="Cost range")
        gr.Markdown("Negative Δ favors RT. Bootstrap intervals are descriptive because cascades share models and test rows. "
                    "TriviaQA and TruthfulQA were run only in the core replay.")
        stats = gr.Dataframe(value=statistics("MMLU", "Shared test costs"), headers=[
            "Seed", "Train rows", "Pairs", "RT AUC", "BO AUC", "Δ AUC", "Descriptive 95% interval",
            "One-sided p", "Two-sided p"], interactive=False)
        gr.on(triggers=[benchmark.change, interval.change], fn=statistics, inputs=[benchmark, interval], outputs=stats)
    with gr.Tab("Evidence Explorer"):
        key = gr.Dropdown(list(NAMES.values()), value="MMLU", label="Benchmark")
        evidence = gr.JSON(label="Seed-2026 paired outcomes and cost bounds", open=False)
        core = load_json(WORK / "table8_replay_summary.json")

        def inspect(name):
            key = next(key for key, value in NAMES.items() if value == name)
            return [row for row in core["pairs"] if row["benchmark"] == key]

        key.change(inspect, key, evidence)
        demo.load(lambda: inspect("MMLU"), outputs=evidence)
        gr.Markdown("The score cache covers RT and grid search in the full-sample experiment. The low-sample replay "
                    "refits both RT and HEBO using the same draw. Two core RT–BO pairs have no positive test cost overlap. "
                    f"[Protocol, deviations and evidence]({REPORT_URL})")
    source.change(lambda choice: gr.update(visible=choice == "Upload CSV"), source, upload, queue=False)
    gr.on(triggers=[source.change, upload.change], fn=lambda choice, file: configure_source(file, choice),
          inputs=[source, upload], outputs=[cascade, count, costs], queue=False)
    run.click(optimize, inputs=[source, upload, cascade, costs, count, seed, weight, methods,
                              objective, limit, search_order, calibrate],
              outputs=[figure, policy, status, download], api_name="optimize", concurrency_limit=1)


if __name__ == "__main__":
    demo.queue(max_size=8).launch(server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
                                  server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
                                  max_file_size="1mb", css=CSS, theme=gr.themes.Soft(primary_hue="emerald"))
