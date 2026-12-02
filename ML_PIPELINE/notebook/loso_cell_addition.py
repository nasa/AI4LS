

def loso_tables(result):
    """Leave-one-study-out results of the run (one row per model, one row per model x held-out study).
    Returns (summary, per_study), or (None, None) if the run has none."""
    loso = (result or {}).get("loso_results") or {}
    if not loso:
        return None, None
    rows, per = [], []
    for model_id, r in loso.items():
        f = lambda k: float(r[k]) if r.get(k) not in (None, "", "nan") else float("nan")
        rows.append({"Algorithm": r.get("algorithm"), "Test_Accuracy_random_split": r.get("test_accuracy"),
                     "LOSO_Accuracy": f("loso_accuracy"), "LOSO_Balanced_Accuracy": f("loso_balanced_accuracy"),
                     "N_Studies": int(f("n_studies")) if r.get("n_studies") else None})
        for p in r.get("per_study") or []:
            per.append({"Algorithm": r.get("algorithm"), "Held_out_study": p.get("study"), "N": p.get("n"),
                        "Accuracy": p.get("accuracy"), "Balanced_Accuracy": p.get("balanced_accuracy"),
                        "Skipped": p.get("skipped")})
    summary = pd.DataFrame(rows).sort_values("LOSO_Balanced_Accuracy", ascending=False).reset_index(drop=True)
    summary["Drop_vs_random_split"] = (summary["Test_Accuracy_random_split"] - summary["LOSO_Accuracy"]).round(3)
    return summary, pd.DataFrame(per)


def plot_loso(summary, per_study, title, path):
    """Per model: test accuracy on the usual random split vs accuracy on studies the model never saw
    (leave-one-study-out), with each held-out study as a dot. A large drop means the model learned
    study-specific structure rather than a flight signal that carries over to a new study."""
    if summary is None or summary.empty:
        return False
    algos = summary["Algorithm"].tolist()
    x = np.arange(len(algos))
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(algos) + 2), 5.4))
    ax.bar(x - 0.2, summary["Test_Accuracy_random_split"].astype(float), 0.38, color="#9aa0a6",
           label="Test accuracy, random split")
    ax.bar(x + 0.2, summary["LOSO_Accuracy"], 0.38, color="#4c78a8", label="Leave-one-study-out accuracy")
    if per_study is not None and not per_study.empty:
        studies = sorted(per_study["Held_out_study"].dropna().unique())
        markers = dict(zip(studies, ["o", "s", "^", "D", "v", "P", "X", "*"] * 3))
        for i, a in enumerate(algos):
            sub = per_study[(per_study["Algorithm"] == a) & per_study["Accuracy"].notna()]
            for _, r in sub.iterrows():
                ax.scatter(i + 0.2, r["Accuracy"], marker=markers[r["Held_out_study"]], s=42, color="#f58518",
                           edgecolor="black", linewidth=0.6, zorder=3,
                           label=f"held out: {r['Held_out_study']}" if i == 0 else None)
    ax.axhline(0.5, ls="--", lw=0.8, color="grey")
    ax.text(-0.55, 0.51, "chance", ha="left", va="bottom", fontsize=8, color="grey")
    ax.set_xticks(x)
    ax.set_xticklabels([a.replace("_", "\n") for a in algos], fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("accuracy")
    ax.set_title(f"Accuracy on unseen studies: {title}", fontsize=12, fontweight="bold", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    finish_figure(fig, path)
    return True
