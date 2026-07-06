import statsmodels.api as sm
from statsmodels.formula.api import ols

def variance_decomposition(
    df,
    metric,
    factors=("model_id", "setting"),
    interactions=(("model_id", "setting"),),
    typ=2,
):
    df = df.copy()
    df = df.dropna(subset=[metric, *factors])

    main_terms = [f"C({f})" for f in factors]
    interaction_terms = [
        ":".join([f"C({f})" for f in inter])
        for inter in interactions
    ]

    formula = f"{metric} ~ " + " + ".join(main_terms + interaction_terms)

    model = ols(formula, data=df).fit()
    anova_tbl = sm.stats.anova_lm(model, typ=typ).reset_index()
    anova_tbl = anova_tbl.rename(columns={"index": "factor"})

    total_ss = anova_tbl["sum_sq"].sum()
    anova_tbl["eta_sq"] = anova_tbl["sum_sq"] / total_ss
    anova_tbl["variance_explained_pct"] = 100 * anova_tbl["eta_sq"]

    return anova_tbl, model, formula