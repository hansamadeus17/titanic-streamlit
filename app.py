"""Titanic Explorer. Run: streamlit run main.py"""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy import stats

# ---- Step 1: page config, title, text -------------------------------
st.set_page_config(page_title="Titanic Explorer", page_icon="🚢",
                   layout="wide")
st.title("Titanic Explorer 🚢")
st.write("Explore the Titanic data, compare three Random Forest "
         "experiments, then predict a passenger's **survival**.")
st.markdown("Data: *Kaggle Titanic training set* (891 passengers)")

# ---- Step 2: rerun model: normal variable vs session_state ----------
clicks = 0
if "clicks" not in st.session_state:
    st.session_state.clicks = 0
if st.sidebar.button("Click me"):
    clicks += 1
    st.session_state.clicks += 1
st.write(f"Normal variable: {clicks} · "
         f"session_state: {st.session_state.clicks}")

# ---- Step 3: load and display the data ------------------------------
HERE = Path(__file__).parent


@st.cache_data
def load_data():
    url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
    return pd.read_csv(url)


df = load_data()
st.dataframe(df, hide_index=True, height=250)
NUMERIC = ["Age", "Fare", "SibSp", "Parch"]

# ---- Step 4: sidebar filter, columns, tabs --------------------------
with st.sidebar:
    column = st.selectbox("Numeric column", NUMERIC, index=1)
    classes = st.multiselect("Passenger class", [1, 2, 3], default=[1, 2, 3])
    sexes = st.multiselect("Sex", ["female", "male"],
                           default=["female", "male"])
    view = df[df["Pclass"].isin(classes) & df["Sex"].isin(sexes)]
    st.download_button("Download filtered CSV", view.to_csv(index=False),
                       file_name="titanic_filtered.csv", mime="text/csv")

if view.empty:
    st.warning("Select at least one class and one sex in the sidebar.")
    st.stop()
view = view.assign(Outcome=view["Survived"].map({0: "Died", 1: "Survived"}))

c1, c2, c3, c4 = st.columns(4)
c1.metric("Passengers", len(view))
c2.metric("Survival rate", f"{view['Survived'].mean():.1%}")
c3.metric("Median age", f"{view['Age'].median():.0f}")
c4.metric("Missing values", int(view[df.columns].isna().sum().sum()))

(t_bar, t_hist, t_box, t_heat, t_scatter, t_qq, t_exp, t_pred) = st.tabs(
    ["Bar chart", "Histogram", "Box plot", "Heatmap", "Scatter plot",
     "Q-Q plot", "Experiments", "Predict survival"])


# ---- Step 5: charts that explain themselves -------------------------
def explain(why, what, so_what):
    st.info(f"**WHY this chart?** {why}\n\n**WHAT it shows:** {what}\n\n"
            f"**SO WHAT?** {so_what}")


with t_bar:
    counts = view["Outcome"].value_counts().reset_index()
    st.plotly_chart(px.bar(counts, x="Outcome", y="count", text="count",
                           color="Outcome"))
    share = view["Outcome"].value_counts(normalize=True)
    explain("The target is categorical: counts show imbalance.",
            ", ".join(f"{k}: {v:.0%}" for k, v in share.items()),
            "Use a stratified split; check recall and F1, not only accuracy.")
    st.plotly_chart(px.histogram(view, x="Pclass", color="Outcome",
                                 barmode="group", title="Survival by class"))

with t_hist:
    st.plotly_chart(px.histogram(view, x=column, nbins=30))
    skew = view[column].skew()
    explain("A histogram shows centre, spread and skew.",
            f"Skewness of {column} = {skew:.2f}.",
            "Strongly skewed; check for extreme values." if abs(skew) > 1
            else "Skew is mild.")

with t_box:
    st.plotly_chart(px.box(view, x="Outcome", y=column, color="Outcome",
                           points="all"))
    medians = view.groupby("Outcome")[column].median()
    q1, q3 = view[column].quantile([0.25, 0.75])
    flagged = ((view[column] < q1 - 1.5 * (q3 - q1)) |
               (view[column] > q3 + 1.5 * (q3 - q1))).sum()
    explain("Box plots compare groups and flag outliers.",
            ", ".join(f"{k}: median {v:.1f}" for k, v in medians.items())
            + f". The 1.5×IQR rule flags {flagged} rows.",
            "A flagged value is not necessarily an error.")

with t_heat:
    cols = ["Survived", "Pclass"] + NUMERIC
    corr = view[cols].corr()
    st.plotly_chart(px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1,
                              color_continuous_scale="RdBu_r"))
    explain("A heatmap shows all pairwise correlations.",
            f"Fare vs Survived: r = {corr.loc['Fare', 'Survived']:.2f}.",
            "Correlation is not causation.")

with t_scatter:
    st.plotly_chart(px.scatter(view, x="Age", y="Fare", color="Outcome"))
    explain("A scatter plot shows two numbers per passenger.",
            "Age against ticket fare, coloured by outcome.",
            "Overlapping groups suggest these two features alone "
            "are not enough.")

with t_qq:
    fig, ax = plt.subplots(figsize=(6, 4))
    _, (_, _, r) = stats.probplot(view[column].dropna(), plot=ax)
    ax.set_title(f"Q-Q plot of {column}")
    st.pyplot(fig, width="content")
    plt.close(fig)
    explain("A Q-Q plot compares quantiles with a normal.",
            f"Fit to the normal line: r = {r:.3f}.",
            "Matters for linear models, not for trees.")

# ---- Step 6: load model, results, form, prediction ------------------
MODEL_FILE = HERE / "models" / "titanic.joblib"
if not MODEL_FILE.exists():
    st.error("No model file. Run python scripts/train_model.py first.")
    st.stop()


@st.cache_resource
def load_model():
    import runpy
    (HERE / "data").mkdir(exist_ok=True)
    df.to_csv(HERE / "data" / "titanic_train.csv", index=False)
    runpy.run_path(str(HERE / "scripts" / "train_model.py"))
    return joblib.load(MODEL_FILE)


bundle = load_model()

with t_exp:
    st.write("Same test set of 179 passengers for all three. "
             "The sidebar filter does not apply here.")
    results = bundle["results"].set_index("Experiment")
    st.dataframe(results.style.format("{:.3f}"))
    st.plotly_chart(px.bar(
        results[["Accuracy", "Balanced accuracy", "Survived recall",
                 "Macro F1"]].T, barmode="group"))
    for col, (name, matrix) in zip(st.columns(3), bundle["matrices"].items()):
        col.plotly_chart(px.imshow(
            matrix, text_auto=True, x=["No", "Yes"], y=["No", "Yes"],
            labels={"x": "Predicted", "y": "Actual"}, title=name),
            key=name)

with t_pred:
    choice = st.selectbox("Model", list(bundle["models"]), index=2)
    with st.form("predict"):
        a, b = st.columns(2)
        pclass = a.selectbox("Passenger class", [1, 2, 3], index=None)
        sex = b.selectbox("Sex", ["female", "male"], index=None)
        age = a.number_input("Age", 0.0, 100.0, value=None)
        fare = b.number_input("Fare", 0.0, 600.0, value=None)
        sibsp = a.number_input("Siblings / spouses aboard", 0, 10, value=None)
        parch = b.number_input("Parents / children aboard", 0, 10, value=None)
        port = a.selectbox("Embarked", ["C", "Q", "S"], index=None,
                           help="C = Cherbourg, Q = Queenstown, "
                                "S = Southampton")
        submitted = st.form_submit_button("Predict survival")

    values = {"Age": age, "Fare": fare, "SibSp": sibsp, "Parch": parch,
              "Pclass": str(pclass) if pclass else None, "Sex": sex,
              "Embarked": port}
    if submitted and None in values.values():
        st.error("Please fill in every field.")
    elif submitted:
        model, cap = bundle["models"][choice]
        if cap:
            values["Fare"] = min(values["Fare"], bundle["fare_limit"])
        X_new = pd.get_dummies(pd.DataFrame([values]), dtype=int)
        X_new = X_new.reindex(columns=bundle["columns"], fill_value=0)
        prob = model.predict_proba(X_new)[0, 1]
        if model.predict(X_new)[0] == 1:
            st.success("Prediction: **Survived**")
        else:
            st.error("Prediction: **Did not survive**")
        st.metric("Model probability of survival", f"{prob:.1%}")
