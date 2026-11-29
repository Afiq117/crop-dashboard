"""Crop recommendation dashboard: XGBoost vs Random Forest on Dey et al. (2024) data,
with a real vs synthetic data comparison. Run with:  streamlit run app.py"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, ConfusionMatrixDisplay)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier

st.set_page_config(page_title="Crop Recommendation Dashboard", layout="wide")

CSV = "Crop_recommendation.csv"
SEED = 42
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
NICE = {"N": "N (kg/ha)", "P": "P (kg/ha)", "K": "K (kg/ha)", "temperature": "Temperature (C)",
        "humidity": "Humidity (%)", "ph": "pH", "rainfall": "Rainfall (mm)"}
AGRI = ["blackgram", "chickpea", "cotton", "jute", "kidneybeans", "lentil", "maize", "mothbeans",
        "mungbean", "muskmelon", "rice"]
HORTI = ["apple", "banana", "coconut", "coffee", "grapes", "mango", "orange", "papaya",
         "pomegranate", "watermelon"]
GROUPS = {"Agricultural": AGRI, "Horticultural": HORTI, "Mixed": AGRI + HORTI}
PAPER = {("XGBoost", "Agricultural"): 99.09, ("XGBoost", "Horticultural"): 99.30, ("XGBoost", "Mixed"): 98.51,
         ("Random Forest", "Agricultural"): 98.48, ("Random Forest", "Horticultural"): 98.67,
         ("Random Forest", "Mixed"): 96.98}


def make_model(name):
    if name == "XGBoost":   # settings reported by Dey et al. (2024)
        return XGBClassifier(learning_rate=0.1, max_depth=17, n_estimators=200, subsample=0.5,
                             gamma=0, random_state=50, n_jobs=-1)
    if name == "MLP":       # my own settings (not from the paper); inputs are scaled first
        return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000,
                                                             random_state=SEED))
    return RandomForestClassifier(max_depth=6, max_features=5, min_samples_split=4,
                                  n_estimators=15, random_state=0)


@st.cache_data
def load():
    df = pd.read_csv(CSV)
    return df[df["label"] != "pigeonpeas"].reset_index(drop=True)   # Dey's 21 crops


@st.cache_data
def split(group):
    df = load()
    s = df[df["label"].isin(GROUPS[group])]
    tr, te = train_test_split(s, test_size=0.3, stratify=s["label"], random_state=SEED)
    return tr.reset_index(drop=True), te.reset_index(drop=True)


@st.cache_resource
def train(group, name):
    tr, te = split(group)
    le = LabelEncoder().fit(tr["label"])
    m = make_model(name).fit(tr[FEATURES], le.transform(tr["label"]))
    proba = m.predict_proba(te[FEATURES])
    pred = le.inverse_transform(m.predict(te[FEATURES]))
    y = te["label"]
    metrics = {"Accuracy": accuracy_score(y, pred),
               "Precision": precision_score(y, pred, average="macro", zero_division=0),
               "Recall": recall_score(y, pred, average="macro", zero_division=0),
               "F1": f1_score(y, pred, average="macro"),
               "AUC": roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=le.classes_)}
    return m, le, pred, metrics


def copula(X, n, rng):
    ranks = stats.rankdata(X, axis=0) / (len(X) + 1)
    Z = stats.norm.ppf(ranks)
    corr = np.corrcoef(Z.T) + 1e-6 * np.eye(X.shape[1])
    U = stats.norm.cdf(rng.multivariate_normal(np.zeros(X.shape[1]), corr, size=n))
    return np.column_stack([np.quantile(X[:, j], U[:, j]) for j in range(X.shape[1])])


@st.cache_data
def synthetic(group):
    tr, _ = split(group)
    rng = np.random.default_rng(SEED)
    parts, lo, hi = [], tr[FEATURES].min().values, tr[FEATURES].max().values
    for crop, g in tr.groupby("label"):
        X = np.clip(copula(g[FEATURES].values, len(g), rng), lo, hi)
        X[:, :3] = np.round(X[:, :3])
        parts.append(pd.DataFrame(X, columns=FEATURES).assign(label=crop))
    return pd.concat(parts, ignore_index=True)


def fit_score(name, train_df, test_df):
    le = LabelEncoder().fit(train_df["label"])
    m = make_model(name).fit(train_df[FEATURES], le.transform(train_df["label"]))
    pred = le.inverse_transform(m.predict(test_df[FEATURES]))
    return accuracy_score(test_df["label"], pred), f1_score(test_df["label"], pred, average="macro")


# ------------------------------------------------------------------ layout
st.title("Crop Recommendation Dashboard")
st.caption("XGBoost, Random Forest and MLP on the dataset of Dey et al. (2024), Heliyon. "
           "Final Year Project, UiTM School of Electrical Engineering.")
st.warning("The data behind this dashboard is documented as **augmented** (Alam et al., 2025): exactly 100 rows "
           "per crop and very clean value ranges. Scores are therefore much higher than real field data would give. "
           "Treat predictions as a demonstration, not farm advice.")

group = st.sidebar.selectbox("Crop group", list(GROUPS), index=2)
model_name = st.sidebar.selectbox("Model", ["XGBoost", "Random Forest", "MLP"])
st.sidebar.markdown("Agricultural = 11 crops, Horticultural = 10 crops, Mixed = all 21 (as in Dey et al.).")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Predict", "Model comparison", "Data explorer", "Real vs synthetic", "Plot matrix"])
df = load()

with tab1:
    st.subheader(f"Predict the best crop ({model_name}, {group} group)")
    tr, _ = split(group)
    start = st.selectbox("Start the sliders from the typical values of", ["(all crops: median)"] + sorted(GROUPS[group]))
    base = tr if start.startswith("(") else tr[tr["label"] == start]
    cols = st.columns(4)
    vals = {}
    for i, f in enumerate(FEATURES):
        lo, hi = float(tr[f].min()), float(tr[f].max())
        vals[f] = cols[i % 4].slider(NICE[f], lo, hi, float(round(base[f].median(), 1)), key=f"{f}|{group}|{start}")
    m, le, _, _ = train(group, model_name)
    proba = m.predict_proba(pd.DataFrame([vals])[FEATURES])[0]
    order = np.argsort(proba)[::-1][:5]
    best = le.classes_[order[0]]
    st.success(f"Recommended crop: **{best}** (probability {proba[order[0]]:.0%})")
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.barh(le.classes_[order][::-1], proba[order][::-1])
    ax.set_xlabel("Probability"); ax.set_title("Top 5 crops")
    st.pyplot(fig)

with tab2:
    st.subheader("Test results on the 30% held-out data")
    rows = []
    for g in GROUPS:
        for n in ["XGBoost", "Random Forest", "MLP"]:
            met = train(g, n)[3]
            rows.append({"Group": g, "Model": n, **{k: round(v, 4) for k, v in met.items()},
                         "Paper accuracy (%)": PAPER.get((n, g)),
                         "Difference (points)": (round(met["Accuracy"] * 100 - PAPER[(n, g)], 2)
                                                 if (n, g) in PAPER else None)})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("Paper accuracy is test accuracy from Table 1 of Dey et al. (2024). The MLP uses my own settings, so it has no paper value. Small differences are "
               "expected because the exact split and sampling are not fully reported.")
    c1, c2 = st.columns(2)
    m, le, pred, _ = train(group, model_name)
    _, te = split(group)
    with c1:
        st.markdown(f"**Confusion matrix: {model_name}, {group}**")
        fig, ax = plt.subplots(figsize=(7, 6))
        ConfusionMatrixDisplay(confusion_matrix(te["label"], pred, labels=le.classes_),
                               display_labels=le.classes_).plot(ax=ax, xticks_rotation=90, colorbar=False)
        st.pyplot(fig)
    with c2:
        st.markdown(f"**Feature importance: {model_name}, {group}**")
        if model_name == "MLP":   # no built-in importance: use permutation importance on the test set
            pi = permutation_importance(m, te[FEATURES], le.transform(te["label"]), n_repeats=5,
                                        random_state=SEED, scoring="f1_macro")
            imp = pd.Series(pi.importances_mean, index=[NICE[f] for f in FEATURES]).sort_values()
        else:
            imp = pd.Series(m.feature_importances_, index=[NICE[f] for f in FEATURES]).sort_values()
        fig, ax = plt.subplots(figsize=(6, 4)); imp.plot.barh(ax=ax)
        st.pyplot(fig)

with tab3:
    st.subheader("Input ranges for each crop")
    feat = st.selectbox("Input", FEATURES, format_func=lambda f: NICE[f])
    sub = df[df["label"].isin(GROUPS[group])]
    order = sub.groupby("label")[feat].median().sort_values().index
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.boxplot(data=sub, x=feat, y="label", order=list(order), orient="h", ax=ax, fliersize=2, linewidth=0.8)
    ax.set_xlabel(NICE[feat]); ax.set_ylabel("")
    st.pyplot(fig)
    st.caption("Box = middle 50% of values. In this augmented dataset many crops sit in tidy, separate ranges, "
               "which is why classification is easy.")
    st.dataframe(sub.describe().round(2))

with tab4:
    st.subheader(f"Synthetic data made from the {group} training set")
    st.markdown("Synthetic rows are generated per crop with a Gaussian copula, using the **training data only**. "
                "All tests on real data use the real held-out test set.")
    tr, te = split(group)
    syn = synthetic(group)
    fid = pd.DataFrame({"Input": [NICE[f] for f in FEATURES],
                        "Real mean": [tr[f].mean() for f in FEATURES],
                        "Synthetic mean": [syn[f].mean() for f in FEATURES],
                        "Real std": [tr[f].std() for f in FEATURES],
                        "Synthetic std": [syn[f].std() for f in FEATURES],
                        "KS statistic (0 = identical)": [stats.ks_2samp(tr[f], syn[f]).statistic for f in FEATURES]}).round(3)
    st.dataframe(fid, hide_index=True)
    feat = st.selectbox("Compare distribution of", FEATURES, format_func=lambda f: NICE[f], key="synfeat")
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.hist(tr[feat], bins=30, alpha=0.6, density=True, label="Real")
    ax.hist(syn[feat], bins=30, alpha=0.6, density=True, label="Synthetic")
    ax.legend(); ax.set_xlabel(NICE[feat])
    st.pyplot(fig)
    if st.button("Run utility test for the selected model"):
        res = []
        for label, a, b in (("Real -> Real", tr, te), ("Synthetic -> Real", syn, te),
                            ("Real + Synthetic -> Real", pd.concat([tr, syn]), te)):
            acc, f1 = fit_score(model_name, a, b)
            res.append({"Setting": label, "Accuracy": round(acc, 4), "F1": round(f1, 4)})
        st.dataframe(pd.DataFrame(res), hide_index=True)
        st.caption("Synthetic -> Real close to Real -> Real means the synthetic data captured the real patterns.")

with tab5:
    st.subheader(f"Plot matrix: {group} crops (like Figures 2 and 3 in Dey et al.)")
    st.caption("Every input plotted against every other input, coloured by crop, with density curves on the diagonal. "
               "The Mixed group has 21 crops and takes longer to draw.")
    pm_group = group

    @st.cache_data
    def matrix_fig(g):
        sub = load()
        sub = sub[sub["label"].isin(GROUPS[g])].rename(columns=NICE)
        sns.set_theme(style="darkgrid")
        grid = sns.pairplot(sub, vars=[NICE[f] for f in FEATURES], hue="label", diag_kind="kde",
                            plot_kws={"s": 8, "alpha": 0.8})
        grid.legend.set_title("Crops")
        fig = grid.figure
        return fig

    if st.button("Draw plot matrix"):
        with st.spinner("Drawing..."):
            st.pyplot(matrix_fig(pm_group))
