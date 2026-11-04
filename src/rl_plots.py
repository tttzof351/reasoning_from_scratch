"""Training figures: three panels for simple/advance, seven for exp."""

from __future__ import annotations
from pathlib import Path

if __package__:
    from .math_types import JsonObject
else:
    from math_types import JsonObject


def render_basic_training_plot(
    path: str | Path, history: list[JsonObject], evaluations: list[JsonObject]
) -> None:
    """Atomically refresh a headless PNG; losses are training objectives, not test loss."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import EngFormatter
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    figure = Figure(figsize=(11, 10), layout="constrained")
    FigureCanvasAgg(figure)
    accuracy_ax, loss_ax, tokens_ax = figure.subplots(3, 1, sharex=True)
    accuracy_ax.set_title("Test accuracy (greedy evaluation)")
    accuracy_ax.set_ylabel("Accuracy, %")
    accuracy_ax.set_ylim(0, 100)
    accuracy_ax.axhline(50, color="gray", linestyle="--", linewidth=1, alpha=0.7)
    if evaluations:
        best = max(evaluations, key=lambda evaluation: evaluation["accuracy"])
        accuracy_ax.text(
            0.02,
            0.94,
            f"Best accuracy: {100 * best['accuracy']:.2f}% (step {best['step']})",
            transform=accuracy_ax.transAxes,
            va="top",
        )
        accuracy_ax.plot(
            [e["step"] for e in evaluations],
            [100 * e["accuracy"] for e in evaluations],
            "o-",
            color="tab:green",
        )
    else:
        accuracy_ax.text(
            0.5, 0.5, "No evaluation yet", ha="center", transform=accuracy_ax.transAxes
        )
    loss_ax.set_title("Training loss per rollout group")
    loss_ax.set_ylabel("Loss")
    tokens_ax.set_title("Cumulative response tokens (EOS included; prompts and eval excluded)")
    tokens_ax.set_ylabel("Tokens")
    tokens_ax.set_xlabel("Training steps (one task per step)")
    tokens_ax.yaxis.set_major_formatter(EngFormatter(sep=""))
    if history:
        x = [h["step"] for h in history]
        loss_ax.plot(
            x,
            [h["loss"] for h in history],
            label="Policy-gradient loss",
            linewidth=1,
            marker=".",
            markersize=3,
            alpha=0.8,
        )
        skipped = [h for h in history if h["skipped"]]
        if skipped:
            loss_ax.scatter(
                [h["step"] for h in skipped],
                [h["loss"] for h in skipped],
                marker="x",
                color="gray",
                label="Skipped update",
            )
        loss_ax.legend()
    if history:
        x = [0] + [h["step"] for h in history]
        trained = [0] + [h["cumulative_train_tokens"] for h in history]
        generated = [0] + [h["cumulative_generated_tokens"] for h in history]
        tokens_ax.plot(x, trained, label="Training targets", color="tab:blue")
        if trained != generated:
            tokens_ax.plot(
                x, generated, "--", label="Generated (including skipped groups)", color="tab:gray"
            )
        tokens_ax.text(
            0.02,
            0.94,
            f"Training targets: {trained[-1]:,}",
            transform=tokens_ax.transAxes,
            va="top",
        )
        if evaluations:
            tokens_ax.scatter(
                [e["step"] for e in evaluations],
                [e["cumulative_train_tokens"] for e in evaluations],
                color="tab:green",
                s=20,
                label="Evaluation points",
                zorder=3,
            )
        tokens_ax.legend(loc="lower right")
    tokens_ax.set_ylim(bottom=0)
    for ax in (accuracy_ax, loss_ax, tokens_ax):
        ax.grid(alpha=0.25)
    path = Path(path)
    temporary = path.with_suffix(".png.tmp")
    try:
        figure.savefig(temporary, format="png", dpi=140)
        temporary.replace(path)
    finally:
        figure.clear()
        temporary.unlink(missing_ok=True)


def render_experimental_training_plot(
    path: str | Path,
    history: list[JsonObject],
    evaluations: list[JsonObject],
    *,
    clip_eps: float | None = None,
    update_history: list[JsonObject] | None = None,
    ratio_level: str = "sequence",
) -> None:
    """Experimental plots: ratios per group, advantages per optimizer batch."""
    ratio_history = history
    advantage_history = (
        history
        if update_history is None
        else [{**update, "step": update["plot_step"]} for update in update_history]
    )
    from matplotlib.figure import Figure
    from matplotlib.ticker import EngFormatter
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    figure = Figure(figsize=(11, 22), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(7, 1, sharex=True)
    accuracy_ax, loss_ax, ratio_ax, clip_ax, advantage_ax, sign_ax, tokens_ax = axes
    accuracy_ax.set_title("Test accuracy (greedy evaluation)")
    accuracy_ax.set_ylabel("Accuracy, %")
    accuracy_ax.set_ylim(0, 100)
    accuracy_ax.axhline(50, color="gray", linestyle="--", linewidth=1, alpha=0.7)
    if evaluations:
        best = max(evaluations, key=lambda evaluation: evaluation["accuracy"])
        accuracy_ax.text(
            0.02,
            0.94,
            f"Best accuracy: {100 * best['accuracy']:.2f}% (step {best['step']})",
            transform=accuracy_ax.transAxes,
            va="top",
        )
        accuracy_ax.plot(
            [e["step"] for e in evaluations],
            [100 * e["accuracy"] for e in evaluations],
            "o-",
            color="tab:green",
        )
    else:
        accuracy_ax.text(
            0.5, 0.5, "No evaluation yet", ha="center", transform=accuracy_ax.transAxes
        )
    loss_ax.set_title("Training loss per rollout group")
    loss_ax.set_ylabel("Loss")
    tokens_ax.set_title("Cumulative response tokens (EOS included; prompts and eval excluded)")
    tokens_ax.set_ylabel("Tokens")
    tokens_ax.set_xlabel("Training steps (one task per step)")
    tokens_ax.yaxis.set_major_formatter(EngFormatter(sep=""))
    if history:
        x = [h["step"] for h in history]
        loss_ax.plot(
            x,
            [h["loss"] for h in history],
            label="Policy-gradient loss",
            linewidth=1,
            marker=".",
            markersize=3,
            alpha=0.8,
        )
        skipped = [h for h in history if h["skipped"]]
        if skipped:
            loss_ax.scatter(
                [h["step"] for h in skipped],
                [h["loss"] for h in skipped],
                marker="x",
                color="gray",
                label="Skipped group",
            )
        loss_ax.legend()
    ratio_ax.set_title(f"Mean {ratio_level} ratio before optimizer step")
    ratio_ax.set_ylabel("Ratio (symlog scale)")
    # Unlike log, symlog also displays zero if exp(log-ratio) underflows.
    ratio_ax.set_yscale("symlog", linthresh=1.0)
    ratio_ax.axhline(1.0, color="black", linestyle=":", linewidth=1, label="Ratio = 1")
    if clip_eps is not None:
        ratio_ax.axhspan(
            max(0.0, 1 - clip_eps),
            1 + clip_eps,
            alpha=0.12,
            color="tab:green",
            label="Clipping interval",
        )
    clip_ax.set_title("Ratios outside interval vs. clipped objective terms")
    clip_ax.set_ylabel("Measured tokens, %" if ratio_level == "token" else "Measured responses, %")
    clip_ax.set_ylim(-3, 103)
    clip_ax.set_yticks(range(0, 101, 20))
    if any(h.get("policy_ratio") is not None for h in ratio_history):
        x = [h["step"] for h in ratio_history]

        def values(key: str, factor: float = 1.0) -> list[float]:
            return [float("nan") if h.get(key) is None else factor * h[key] for h in ratio_history]

        ratio_ax.plot(
            x,
            values("policy_ratio"),
            color="tab:orange",
            linewidth=1,
            marker=".",
            markersize=3,
            label="Mean raw ratio",
        )
        ratio_ax.plot(
            x,
            values("policy_ratio_clipped"),
            color="tab:blue",
            linewidth=1,
            marker=".",
            markersize=3,
            label="Mean clamped ratio",
        )
        clip_ax.plot(
            x,
            values("ratio_outside_clip_fraction", 100),
            color="tab:orange",
            linewidth=1,
            marker=".",
            markersize=3,
            label="Outside clipping interval",
        )
        clip_ax.plot(
            x,
            values("clipped_objective_fraction", 100),
            color="tab:purple",
            linewidth=1,
            marker=".",
            markersize=3,
            label="Clipped objective (advantage sign matters)",
        )
        clip_ax.legend(loc="upper right")
    else:
        for ax in (ratio_ax, clip_ax):
            ax.text(0.5, 0.5, "No measured ratios yet", ha="center", transform=ax.transAxes)
    ratio_ax.legend(loc="upper right")
    ratio_ax.text(
        0.02,
        0.96,
        "Skipped groups have no ratio measurement",
        transform=ratio_ax.transAxes,
        va="top",
        fontsize=9,
    )
    advantage_ax.set_title("Advantages per optimizer batch (including skipped groups)")
    advantage_ax.set_ylabel("Advantage")
    advantage_ax.axhline(0.0, color="black", linestyle=":", linewidth=1)
    sign_ax.set_title("Advantage signs and groups with no relative reward signal")
    sign_ax.set_ylabel("Share, %")
    sign_ax.set_ylim(-3, 103)
    sign_ax.set_yticks(range(0, 101, 20))
    if any(h.get("advantage_mean") is not None for h in advantage_history):
        x = [h["step"] for h in advantage_history]

        def advantage_values(key: str, factor: float = 1.0) -> list[float]:
            return [
                float("nan") if h.get(key) is None else factor * h[key] for h in advantage_history
            ]

        advantage_ax.fill_between(
            x,
            advantage_values("advantage_min"),
            advantage_values("advantage_max"),
            alpha=0.15,
            color="tab:blue",
            label="Min-max range",
        )
        for key, label, color in (
            ("advantage_mean", "Mean", "tab:blue"),
            ("advantage_std", "Std (population)", "tab:orange"),
        ):
            advantage_ax.plot(
                x,
                advantage_values(key),
                marker=".",
                markersize=3,
                linewidth=1,
                color=color,
                label=label,
            )
        for key, label, color in (
            ("advantage_positive_fraction", "Positive responses", "tab:green"),
            ("advantage_negative_fraction", "Negative responses", "tab:red"),
            ("advantage_zero_fraction", "Zero responses", "tab:gray"),
        ):
            sign_ax.plot(
                x,
                advantage_values(key, 100),
                marker=".",
                markersize=3,
                linewidth=1,
                color=color,
                label=label,
            )
        sign_ax.plot(
            x,
            advantage_values("zero_advantage_group_fraction", 100),
            "--",
            color="black",
            label="All-zero groups",
        )
        advantage_ax.legend(loc="upper right")
        sign_ax.legend(loc="upper right")
    else:
        for ax in (advantage_ax, sign_ax):
            ax.text(0.5, 0.5, "No measured advantages yet", ha="center", transform=ax.transAxes)
    if history:
        x = [0] + [h["step"] for h in history]
        trained = [0] + [h["cumulative_train_tokens"] for h in history]
        generated = [0] + [h["cumulative_generated_tokens"] for h in history]
        tokens_ax.plot(x, trained, label="Training targets", color="tab:blue")
        if trained != generated:
            tokens_ax.plot(
                x, generated, "--", label="Generated (including skipped groups)", color="tab:gray"
            )
        tokens_ax.text(
            0.02,
            0.94,
            f"Training targets: {trained[-1]:,}",
            transform=tokens_ax.transAxes,
            va="top",
        )
        if evaluations:
            tokens_ax.scatter(
                [e["step"] for e in evaluations],
                [e["cumulative_train_tokens"] for e in evaluations],
                color="tab:green",
                s=20,
                label="Evaluation points",
                zorder=3,
            )
        tokens_ax.legend(loc="lower right")
    tokens_ax.set_ylim(bottom=0)
    for ax in axes:
        ax.grid(alpha=0.25)
    path = Path(path)
    temporary = path.with_suffix(".png.tmp")
    try:
        figure.savefig(temporary, format="png", dpi=140)
        temporary.replace(path)
    finally:
        figure.clear()
        temporary.unlink(missing_ok=True)
