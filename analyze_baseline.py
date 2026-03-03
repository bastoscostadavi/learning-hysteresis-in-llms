"""Visualize baseline results: summary table, bar chart, and heatmap."""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from config import RESULTS_DIR, SUBJECTS


def load_results() -> dict:
    """Load baseline results from JSON."""
    path = RESULTS_DIR / "baseline.json"
    with open(path) as f:
        return json.load(f)


def build_accuracy_table(results: dict) -> pd.DataFrame:
    """Build a DataFrame with rows=models, cols=test subjects."""
    base_model = results["base_model"]
    subjects = results["subjects"]

    # Initialize table with model labels as rows
    row_labels = [f"Base ({base_model})"]
    for s in subjects:
        row_labels.append(f"FT on {s}")

    col_labels = [s for s in subjects]
    table = pd.DataFrame(index=row_labels, columns=col_labels, dtype=float)

    # Fill baseline row
    for r in results["baseline_evaluations"]:
        table.loc[row_labels[0], r["subject"]] = r["accuracy"]

    # Fill fine-tuned rows
    for r in results["finetune_evaluations"]:
        row_label = f"FT on {r['training_subject']}"
        table.loc[row_label, r["subject"]] = r["accuracy"]

    return table


def print_summary_table(table: pd.DataFrame):
    """Print a formatted summary table."""
    print("\n" + "=" * 80)
    print("BASELINE RESULTS — Accuracy Table")
    print("=" * 80)
    formatted = table.map(lambda x: f"{x:.2%}" if pd.notna(x) else "N/A")
    print(formatted.to_string())
    print()


def plot_bar_chart(table: pd.DataFrame):
    """Bar chart comparing zero-shot vs fine-tuned per subject."""
    subjects = table.columns.tolist()
    base_row = table.iloc[0]

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(subjects))
    width = 0.2

    # Base model bars
    ax.bar(x - 1.5 * width, base_row.values, width, label="Base model", color="#4C72B0")

    # Fine-tuned model bars (matched: FT on subject X evaluated on subject X)
    colors = ["#DD8452", "#55A868", "#C44E52"]
    for i, subject in enumerate(subjects):
        ft_row_label = f"FT on {subject}"
        ft_accuracies = table.loc[ft_row_label, subjects].values
        ax.bar(x + (i - 0.5) * width, ft_accuracies, width,
               label=ft_row_label, color=colors[i], alpha=0.85)

    ax.set_ylabel("Accuracy")
    ax.set_title("Baseline: Zero-shot vs Fine-tuned per Subject")
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("_", " ").title() for s in subjects], rotation=15)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = RESULTS_DIR / "baseline_bar_chart.png"
    plt.savefig(path, dpi=150)
    print(f"Bar chart saved to {path}")
    plt.close()


def plot_heatmap(table: pd.DataFrame):
    """Heatmap of the 3x3 transfer matrix (fine-tuned rows only)."""
    # Extract only the fine-tuned rows
    ft_table = table.iloc[1:]  # skip base model row
    subjects = table.columns.tolist()

    fig, ax = plt.subplots(figsize=(8, 6))
    data = ft_table.values.astype(float)

    im = ax.imshow(data, cmap="YlGnBu", aspect="auto", vmin=0, vmax=1)

    # Labels
    ax.set_xticks(range(len(subjects)))
    ax.set_xticklabels([s.replace("_", " ").title() for s in subjects], rotation=20)
    ax.set_yticks(range(len(ft_table)))
    ax.set_yticklabels([s.replace("FT on ", "").replace("_", " ").title()
                        for s in ft_table.index])

    ax.set_xlabel("Evaluated On (Test Subject)")
    ax.set_ylabel("Trained On")
    ax.set_title("Transfer Matrix: Fine-tuned Model × Test Subject")

    # Annotate cells with accuracy values
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            color = "white" if val > 0.7 else "black"
            ax.text(j, i, f"{val:.1%}", ha="center", va="center",
                    color=color, fontsize=12, fontweight="bold")

    plt.colorbar(im, ax=ax, label="Accuracy")
    plt.tight_layout()
    path = RESULTS_DIR / "transfer_heatmap.png"
    plt.savefig(path, dpi=150)
    print(f"Heatmap saved to {path}")
    plt.close()


def main():
    results = load_results()
    table = build_accuracy_table(results)

    print_summary_table(table)
    plot_bar_chart(table)
    plot_heatmap(table)

    print("Analysis complete.")


if __name__ == "__main__":
    main()
