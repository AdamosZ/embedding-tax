from __future__ import annotations

from pathlib import Path

import pandas as pd

from .models import REGISTRY

COLORS = {"en->en": "#2a6fdb", "fr->fr": "#e0782b", "en->fr": "#7a7a7a"}
NAMES = {"en->en": "English question, English passages",
         "fr->fr": "French question, French passages",
         "en->fr": "English question, French passages"}


def chart(res: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    d = res[(res.metric == "hit1") & res.pair.isin(COLORS)]
    order = [m.key for m in REGISTRY if m.key in set(d.model)]
    en = d[d.pair == "en->en"].set_index("model").value
    order = sorted(order, key=lambda k: en.get(k, 0))
    labels = d.drop_duplicates("model").set_index("model").label

    fig, ax = plt.subplots(figsize=(10, 0.62 * len(order) + 1.6), constrained_layout=True)
    y = np.arange(len(order))
    h = 0.26
    for i, pair in enumerate(["en->fr", "fr->fr", "en->en"]):
        s = d[d.pair == pair].set_index("model").reindex(order)
        ax.barh(y + (i - 1) * h, s.value * 100, h, color=COLORS[pair], label=NAMES[pair],
                xerr=[(s.value - s.ci_lo) * 100, (s.ci_hi - s.value) * 100],
                error_kw={"elinewidth": 0.8, "ecolor": "#333"})
    ax.set_yticks(y, [labels[k] for k in order])
    ax.set_xlabel("Right passage ranked first (% of 900 questions, 95% CI)")
    ax.set_xlim(0, 100)
    ax.set_title("Does search work as well in French? Same 900 questions, same 488 passages (Belebele)",
                 loc="left", fontsize=11)
    handles, lbls = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], lbls[::-1], loc="lower right", fontsize=8.5, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150)
