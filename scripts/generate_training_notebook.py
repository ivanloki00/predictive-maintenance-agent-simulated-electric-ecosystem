"""Generate the reproducible model-training evaluation notebook."""

from pathlib import Path

import nbformat as nb


NOTEBOOK_PATH = Path("notebooks/model_training_evaluation.ipynb")


def markdown(text: str):
    return nb.v4.new_markdown_cell(text)


def code(source: str):
    return nb.v4.new_code_cell(source)


def main() -> None:
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    notebook = nb.v4.new_notebook(
        cells=[
            markdown(
                "# Entrenamiento especializado y evaluación\n\n"
                "Este notebook prepara ejecuciones sintéticas, entrena un MLP "
                "sobre ventanas causales aplastadas y lo compara con una "
                "regresión logística sobre la última ventana. Todas las "
                "métricas son sintéticas y no validan equipos reales."
            ),
            code(
                'from pathlib import Path\n'
                'import sys\n'
                'root = Path.cwd()\n'
                'if not (root / "predictive_maintenance").exists():\n'
                '    root = root.parent\n'
                'sys.path.insert(0, str(root))\n'
                'from predictive_maintenance.training_demo import run_training\n\n'
                'output_dir = Path("artifacts/model-training")\n'
                'report = run_training(output_dir, seed=42)\n'
                'print({\n'
                '    "feature_count": report["feature_count"],\n'
                '    "threshold": report["validation_threshold"],\n'
                '    "class_counts": report["class_counts"],\n'
                '})'
            ),
            code(
                'import matplotlib.pyplot as plt\n'
                'import seaborn as sns\n\n'
                'sns.set_theme(style="whitegrid")\n'
                'history = report["learning_history"]\n'
                'fig, axes = plt.subplots(1, 2, figsize=(12, 4))\n'
                'axes[0].plot(\n'
                '    [point["iteration"] for point in history],\n'
                '    [point["loss"] for point in history],\n'
                '    marker="o",\n'
                ')\n'
                'axes[0].set(title="Curva de pérdida del MLP", xlabel="Iteración", ylabel="Loss")\n'
                'validation = [\n'
                '    point["validation_score"] for point in history\n'
                '    if point["validation_score"] is not None\n'
                ']\n'
                'axes[1].plot(range(1, len(validation) + 1), validation, marker="o", color="tab:orange")\n'
                'axes[1].set(title="Accuracy interno de validación", xlabel="Iteración", ylabel="Accuracy")\n'
                'plt.tight_layout()\n'
                'plt.show()'
            ),
            code(
                'labels = ["negativo", "positivo"]\n'
                'counts = {\n'
                '    split: [\n'
                '        report["class_counts"][split]["negative"],\n'
                '        report["class_counts"][split]["positive"],\n'
                '    ]\n'
                '    for split in ("train", "validation", "test")\n'
                '}\n'
                'fig, ax = plt.subplots(figsize=(8, 4))\n'
                'offsets = (0, 0.22, 0.44)\n'
                'for offset, split in zip(offsets, ("train", "validation", "test")):\n'
                '    ax.bar([offset, offset + 1], counts[split], width=0.18, label=split)\n'
                'ax.set_xticks([0.22, 1.22], labels=labels)\n'
                'ax.set_ylabel("Ventanas")\n'
                'ax.set_title("Distribución de clases por partición")\n'
                'ax.legend()\n'
                'plt.show()'
            ),
            code(
                'splits = ["train", "validation", "test"]\n'
                'metric_names = ["balanced_accuracy", "pr_auc", "roc_auc"]\n'
                'fig, axes = plt.subplots(1, len(metric_names), figsize=(15, 4))\n'
                'for ax, name in zip(axes, metric_names):\n'
                '    for model, color in (("sequential", "tab:blue"), ("baseline", "tab:orange")):\n'
                '        values = [\n'
                '            report[f"{model}_metrics"][split][name] or 0\n'
                '            for split in splits\n'
                '        ]\n'
                '        ax.plot(splits, values, marker="o", label=model, color=color)\n'
                '    ax.set_title(name)\n'
                '    ax.set_ylim(0, 1)\n'
                '    ax.legend()\n'
                'plt.tight_layout()\n'
                'plt.show()'
            ),
            code(
                'fig, axes = plt.subplots(1, 2, figsize=(12, 4))\n'
                'for model, color in (("sequential", "tab:blue"), ("baseline", "tab:orange")):\n'
                '    curve = report["test_curves"][model]\n'
                '    axes[0].plot(curve["pr_recall"], curve["pr_precision"], label=model, color=color)\n'
                '    axes[1].plot(curve["roc_fpr"], curve["roc_tpr"], label=model, color=color)\n'
                'axes[0].set(title="PR curve - test", xlabel="Recall", ylabel="Precision")\n'
                'axes[0].legend()\n'
                'axes[1].plot([0, 1], [0, 1], "k--", alpha=0.5)\n'
                'axes[1].set(title="ROC curve - test", xlabel="FPR", ylabel="TPR")\n'
                'axes[1].legend()\n'
                'plt.tight_layout()\n'
                'plt.show()'
            ),
            code(
                'import numpy as np\n'
                'fig, axes = plt.subplots(1, 2, figsize=(9, 4))\n'
                'for ax, (model, title) in zip(\n'
                '    axes,\n'
                '    ((\"sequential\", \"MLP secuencial\"), (\"baseline\", \"Baseline logístico\")),\n'
                '):\n'
                '    matrix = report[f"{model}_metrics"]["test"]["confusion_matrix"]\n'
                '    sns.heatmap(\n'
                '        np.asarray(matrix), annot=True, fmt="d", cmap="Blues",\n'
                '        ax=ax, cbar=False, xticklabels=["neg", "pos"], yticklabels=["neg", "pos"],\n'
                '    )\n'
                '    ax.set(title=f"{title} - test", xlabel="Predicción", ylabel="Real")\n'
                'plt.tight_layout()\n'
                'plt.show()'
            ),
            code(
                'import pandas as pd\n'
                'rows = []\n'
                'for profile_name, values in report["test_events"]["by_profile"].items():\n'
                '    binary = dict(values["binary"])\n'
                '    binary["profile"] = profile_name\n'
                '    binary["window_count"] = values["window_count"]\n'
                '    rows.append(binary)\n'
                'display(pd.DataFrame(rows).set_index("profile"))\n'
                'print(report["test_events"]["overall"])'
            ),
            markdown(
                "## Conclusión y límites\n\n"
                "- El umbral se selecciona con validación; test se usa una sola vez.\n"
                "- Train/validation/test se generan por ejecuciones completas, por lo "
                "que no se mezclan ejecuciones entre particiones.\n"
                "- Los pesos balanceados ayudan al entrenamiento, pero no garantizan "
                "rendimiento operativo.\n"
                "- Comparar PR-AUC, recall, especificidad y falsas alarmas por hora, "
                "no solo accuracy.\n"
                "- Los datos son completamente sintéticos. Las métricas no certifican "
                "precisión ni seguridad de equipos reales."
            ),
        ],
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.14"},
        },
    )
    nb.write(notebook, NOTEBOOK_PATH)


if __name__ == "__main__":
    main()
