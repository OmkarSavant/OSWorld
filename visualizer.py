"""
OSWorld Results Visualizer

A Streamlit dashboard for comparing benchmark results across models.

Usage:
    pip install streamlit plotly
    streamlit run visualizer.py -- --result_dir ./results

Features:
- Per-model and per-domain success rates as bar charts
- Side-by-side model comparison
- Category-level aggregation (Office, Daily, Professional)
- Trajectory viewer: step-by-step screenshots + actions for individual tasks
"""

import argparse
import json
import os
import sys
import base64
from collections import defaultdict
from pathlib import Path

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

# -----------------------------------------------------------------------
# Data loading
# -----------------------------------------------------------------------

DOMAIN_ORDER = [
    "chrome", "gimp", "libreoffice_calc", "libreoffice_impress",
    "libreoffice_writer", "multi_apps", "os", "thunderbird", "vlc", "vs_code",
]

CATEGORIES = {
    "Office": ["libreoffice_calc", "libreoffice_impress", "libreoffice_writer"],
    "Daily": ["vlc", "thunderbird", "chrome"],
    "Professional": ["gimp", "vs_code"],
    "Multi-App": ["multi_apps", "os"],
}


def scan_results(result_dir: str) -> dict:
    """
    Scan the results directory and return structured data.

    Returns:
        {
            model_key: {
                "model": str,
                "action_space": str,
                "observation_type": str,
                "domains": {
                    domain: {
                        task_id: {
                            "score": float,
                            "result_dir": str,
                        }
                    }
                }
            }
        }
    """
    results = {}
    result_path = Path(result_dir)

    if not result_path.exists():
        return results

    for action_space_dir in result_path.iterdir():
        if not action_space_dir.is_dir():
            continue
        action_space = action_space_dir.name

        for obs_type_dir in action_space_dir.iterdir():
            if not obs_type_dir.is_dir():
                continue
            obs_type = obs_type_dir.name

            for model_dir in obs_type_dir.iterdir():
                if not model_dir.is_dir():
                    continue
                model_name = model_dir.name

                model_key = f"{model_name} ({action_space}/{obs_type})"
                model_data = {
                    "model": model_name,
                    "action_space": action_space,
                    "observation_type": obs_type,
                    "domains": defaultdict(dict),
                }

                for domain_dir in model_dir.iterdir():
                    if not domain_dir.is_dir() or domain_dir.name == "onboard":
                        continue
                    domain = domain_dir.name

                    for task_dir in domain_dir.iterdir():
                        if not task_dir.is_dir():
                            continue
                        task_id = task_dir.name
                        result_file = task_dir / "result.txt"

                        if result_file.exists():
                            try:
                                score = float(result_file.read_text().strip())
                            except (ValueError, TypeError):
                                score = 0.0
                        else:
                            continue  # Skip unfinished tasks

                        model_data["domains"][domain][task_id] = {
                            "score": score,
                            "result_dir": str(task_dir),
                        }

                if model_data["domains"]:
                    results[model_key] = model_data

    return results


def compute_stats(model_data: dict) -> dict:
    """Compute per-domain and category statistics."""
    domain_stats = {}
    for domain in DOMAIN_ORDER:
        tasks = model_data["domains"].get(domain, {})
        if tasks:
            scores = [t["score"] for t in tasks.values()]
            domain_stats[domain] = {
                "total": len(scores),
                "success": sum(scores),
                "rate": sum(scores) / len(scores) * 100,
            }
        else:
            domain_stats[domain] = {"total": 0, "success": 0, "rate": 0.0}

    # Category stats
    category_stats = {}
    for cat_name, domains in CATEGORIES.items():
        all_scores = []
        for d in domains:
            tasks = model_data["domains"].get(d, {})
            all_scores.extend(t["score"] for t in tasks.values())
        if all_scores:
            category_stats[cat_name] = {
                "total": len(all_scores),
                "success": sum(all_scores),
                "rate": sum(all_scores) / len(all_scores) * 100,
            }
        else:
            category_stats[cat_name] = {"total": 0, "success": 0, "rate": 0.0}

    # Overall
    all_scores = []
    for tasks in model_data["domains"].values():
        all_scores.extend(t["score"] for t in tasks.values())
    overall = {
        "total": len(all_scores),
        "success": sum(all_scores),
        "rate": sum(all_scores) / len(all_scores) * 100 if all_scores else 0.0,
    }

    return {
        "domains": domain_stats,
        "categories": category_stats,
        "overall": overall,
    }


def load_trajectory(task_dir: str) -> list:
    """Load trajectory data from a task directory."""
    traj_file = os.path.join(task_dir, "traj.jsonl")
    if not os.path.exists(traj_file):
        return []

    entries = []
    with open(traj_file, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return entries


def get_screenshot_base64(task_dir: str, filename: str) -> str | None:
    """Read a screenshot and return as base64 for display."""
    filepath = os.path.join(task_dir, filename)
    if os.path.exists(filepath):
        with open(filepath, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    return None


# -----------------------------------------------------------------------
# Streamlit UI
# -----------------------------------------------------------------------

def main():
    st.set_page_config(page_title="OSWorld Results", layout="wide")
    st.title("OSWorld Benchmark Results")

    # Determine result_dir from CLI args or default
    result_dir = "./results"
    if "--result_dir" in sys.argv:
        idx = sys.argv.index("--result_dir")
        if idx + 1 < len(sys.argv):
            result_dir = sys.argv[idx + 1]

    result_dir = st.sidebar.text_input("Results directory", value=result_dir)

    # Scan results
    all_results = scan_results(result_dir)

    if not all_results:
        st.warning(f"No results found in `{result_dir}`. Run a benchmark first.")
        return

    # Sidebar: model selection
    st.sidebar.header("Models")
    model_keys = sorted(all_results.keys())
    selected_models = st.sidebar.multiselect(
        "Select models to compare",
        model_keys,
        default=model_keys,
    )

    if not selected_models:
        st.info("Select at least one model from the sidebar.")
        return

    # Compute stats for selected models
    stats = {}
    for mk in selected_models:
        stats[mk] = compute_stats(all_results[mk])

    # ----- Overall comparison -----
    st.header("Overall Success Rate")
    col1, col2 = st.columns([2, 1])

    with col1:
        fig = go.Figure()
        for mk in selected_models:
            s = stats[mk]["overall"]
            fig.add_trace(go.Bar(
                x=[mk],
                y=[s["rate"]],
                text=[f'{s["rate"]:.1f}% ({s["success"]:.0f}/{s["total"]})'],
                textposition="outside",
                name=mk,
            ))
        fig.update_layout(
            yaxis_title="Success Rate (%)",
            yaxis_range=[0, 100],
            showlegend=False,
            height=400,
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        for mk in selected_models:
            s = stats[mk]["overall"]
            st.metric(
                label=mk,
                value=f'{s["rate"]:.1f}%',
                delta=f'{s["success"]:.0f}/{s["total"]} tasks',
            )

    # ----- Per-domain comparison -----
    st.header("Per-Domain Success Rates")

    fig = go.Figure()
    for mk in selected_models:
        rates = [stats[mk]["domains"][d]["rate"] for d in DOMAIN_ORDER]
        fig.add_trace(go.Bar(
            x=DOMAIN_ORDER,
            y=rates,
            name=all_results[mk]["model"],
        ))
    fig.update_layout(
        barmode="group",
        yaxis_title="Success Rate (%)",
        yaxis_range=[0, 100],
        xaxis_tickangle=-45,
        height=500,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Detailed table
    st.subheader("Detailed Results")
    table_data = {"Domain": DOMAIN_ORDER}
    for mk in selected_models:
        model_name = all_results[mk]["model"]
        table_data[model_name] = [
            f'{stats[mk]["domains"][d]["success"]:.0f}/{stats[mk]["domains"][d]["total"]}'
            for d in DOMAIN_ORDER
        ]
    st.dataframe(table_data, use_container_width=True)

    # ----- Category comparison -----
    st.header("Category Success Rates")
    cat_names = list(CATEGORIES.keys())

    fig = go.Figure()
    for mk in selected_models:
        rates = [stats[mk]["categories"][c]["rate"] for c in cat_names]
        fig.add_trace(go.Bar(
            x=cat_names,
            y=rates,
            name=all_results[mk]["model"],
        ))
    fig.update_layout(
        barmode="group",
        yaxis_title="Success Rate (%)",
        yaxis_range=[0, 100],
        height=400,
    )
    st.plotly_chart(fig, use_container_width=True)

    # ----- Trajectory viewer -----
    st.header("Trajectory Viewer")
    st.markdown("Inspect individual task runs: step-by-step screenshots and actions.")

    # Select model
    viewer_model = st.selectbox("Model", selected_models)
    model_data = all_results[viewer_model]

    # Select domain
    available_domains = sorted(model_data["domains"].keys())
    viewer_domain = st.selectbox("Domain", available_domains)

    # Select task
    tasks = model_data["domains"].get(viewer_domain, {})
    if not tasks:
        st.info("No tasks in this domain.")
        return

    task_ids = sorted(tasks.keys())
    task_labels = [
        f"{tid} ({'PASS' if tasks[tid]['score'] > 0 else 'FAIL'})"
        for tid in task_ids
    ]
    viewer_task_idx = st.selectbox("Task", range(len(task_ids)), format_func=lambda i: task_labels[i])
    task_id = task_ids[viewer_task_idx]
    task_info = tasks[task_id]

    st.markdown(f"**Score:** {task_info['score']}")

    # Load and display trajectory
    traj = load_trajectory(task_info["result_dir"])
    if not traj:
        st.info("No trajectory data available for this task.")
        return

    for entry in traj:
        if "Error" in entry:
            st.error(f"Error: {entry['Error']}")
            continue

        step_num = entry.get("step_num", "?")
        action = entry.get("action", "")
        screenshot_file = entry.get("screenshot_file", "")

        with st.expander(f"Step {step_num}", expanded=(step_num == 1)):
            # Show action
            if isinstance(action, dict):
                action_display = action.get("action", str(action))
            else:
                action_display = str(action)
            st.code(action_display, language="python")

            # Show response/reasoning if available
            response = entry.get("response", "")
            if response:
                st.markdown(f"**Model response:** {response[:500]}")

            # Show screenshot
            if screenshot_file:
                img_b64 = get_screenshot_base64(task_info["result_dir"], screenshot_file)
                if img_b64:
                    st.image(
                        f"data:image/png;base64,{img_b64}",
                        caption=f"After step {step_num}",
                        use_container_width=True,
                    )

            # Show reward/done status
            reward = entry.get("reward", 0)
            done = entry.get("done", False)
            st.markdown(f"**Reward:** {reward} | **Done:** {done}")


if __name__ == "__main__":
    main()
