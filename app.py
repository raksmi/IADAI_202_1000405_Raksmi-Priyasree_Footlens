        ("Avg team drop", f"{p['Team Performance Drop'].mean():.2f}" if p["Team Performance Drop"].notna().any() else "n/a", "Goal difference"),
        ("Rating change", f"{p['Rating Change'].mean():+.2f}" if p["Rating Change"].notna().any() else "n/a", "After minus before"),
    ])
    st.dataframe(p[["Name", "Team Name", "Position", "Age", "Season", "Injury", "Date of Injury", "Date of return",
                    "Injury Duration", "Team Performance Drop", "Rating Change"]],
                 use_container_width=True, hide_index=True)

    st.subheader("Compare two clubs")
    clubs = sorted(df["Team Name"].dropna().astype(str).unique())
    a, b = st.columns(2)
    with a:
        ca = st.selectbox("Club A", clubs, key="tool_ca")
    with b:
        cb = st.selectbox("Club B", clubs, index=min(1, len(clubs) - 1), key="tool_cb")
    comp = []
    for c in [ca, cb]:
        q = df[df["Team Name"] == c]
        comp.append({"Club": c, "Injuries": len(q), "Avg duration": q["Injury Duration"].mean(),
                     "Avg drop": q["Team Performance Drop"].mean(), "Absence win %": win_prob(q, "missed_match")})
    st.dataframe(pd.DataFrame(comp).style.format({"Avg duration": "{:.1f}", "Avg drop": "{:.2f}", "Absence win %": "{:.1%}"}),
                 use_container_width=True, hide_index=True)

    st.subheader("Predict the team impact of an injury")
    st.info("Based on past patterns in this dataset. It isn't a medical forecast or a guarantee about future matches.")
    m = train_model(df)
    if m is None:
        st.info("Not enough valid records to train the prediction model.")
        return
    metric_row([("Test MAE", f"{m['mae']:.2f}", "Mean absolute error in goal-difference units; lower is better"),
                ("Test R²", f"{m['r2']:.2f}", "Held-out test score; can be negative if predictions are poor"),
                ("Training rows", f"{m['n_train']:,}", "80% of eligible records")])
    if m["r2"] < 0:
        st.warning("The current test score is below a simple mean baseline. Treat individual predictions as exploratory, not reliable forecasts.")
    elif m["r2"] < 0.3:
        st.warning("The model has limited predictive power on the held-out data. Use the result cautiously.")
    else:
        st.caption("The model shows some predictive signal on the held-out split, but results are estimates from historical records—not certainty about future matches.")
    left, right = st.columns(2, gap="large")
    with left:
        pa = st.number_input("Age", float(df["Age"].min()), float(df["Age"].max()), med("Age", 25.0), 1.0, key="tpa")
        pf = st.number_input("FIFA rating", float(df["FIFA rating"].min()), float(df["FIFA rating"].max()),
                             med("FIFA rating", 75.0), .1, key="tpf")
        pp = st.selectbox("Position", sorted(df["Position"].dropna().astype(str).unique()), key="tpp")
        pi = st.selectbox("Injury", sorted(df["Injury"].dropna().astype(str).unique()), key="tpi")
        pc = st.selectbox("Club", clubs, key="tpc")
        ps = st.selectbox("Season", sorted(df["Season"].dropna().astype(str).unique()), key="tps")
        pg = st.number_input("Avg goal difference before", value=med("Avg GD Before"), step=.1, key="tpg")
        pr = st.number_input("Avg rating before", value=med("Avg Rating Before", 6.5), step=.1, key="tpr")
        row = pd.DataFrame([{"Age": pa, "FIFA rating": pf, "Position": pp, "Injury": pi, "Team Name": pc,
                             "Season": ps, "Avg GD Before": pg, "Avg Rating Before": pr}])
        est = float(m["pipe"].predict(row)[0])
        hist = df["Team Performance Drop"].dropna()
        pctile = float((hist <= est).mean())
        metric_row([("Predicted drop", f"{est:.2f}", "Goal difference"),
                    ("Percentile", f"{pctile:.0%}", "Where this sits in the historical data"),
                    ("Impact level", "High" if est > .75 else "Moderate" if est > .25 else "Low", "Same cutoffs as the Impact level filter")])
    with right:
        fi = pd.DataFrame({"Feature": m["names"], "Importance": m["imps"]}).nlargest(12, "Importance")
        fi["Feature"] = fi["Feature"].str.replace(r"^(num__|cat__)", "", regex=True)
        show(px.bar(fi.sort_values("Importance"), x="Importance", y="Feature", orientation="h",
                    title="What the model relies on most"), 520)


    insight_box("Using the prediction responsibly", "Use the model to explore patterns in this dataset, not as a certain forecast. The test MAE describes typical prediction error in goal-difference units; a low or negative R² can mean the available features do not predict the outcome reliably.")


@page
def data_page():
    header("Data and methodology", "How the numbers are built, and a look at the underlying data.")
    metric_row([("Raw records", f"{len(df):,}", "In the CSV"), ("Filtered", f"{len(data):,}", "Current view"),
                ("Players", f"{df['Name'].nunique():,}", "Unique"), ("Clubs", f"{df['Team Name'].nunique():,}", "Unique")])
    st.subheader("Missing values")
    cols = ["Name", "Team Name", "Position", "Age", "FIFA rating", "Injury", "Date of Injury", "Date of return",
            "Team Performance Drop", "Avg Rating Before", "Avg Rating After"]
    dq = pd.DataFrame({"Field": [c for c in cols if c in data.columns],
                       "Missing": [int(data[c].isna().sum()) for c in cols if c in data.columns]})
    dq["Missing %"] = dq["Missing"] / max(len(data), 1)
    st.dataframe(dq.style.format({"Missing %": "{:.1%}"}), use_container_width=True, hide_index=True)
    st.subheader("How things are calculated")
    st.markdown("""
- **Injury duration** = return date - injury date, in days. Rows where the return date is before the injury date are treated as missing.
- **Average GD before / during / after** = mean goal difference over the three matches in each window.
- **Team performance drop** = average GD before - average GD during.
- **Rating change** = average player rating after - average player rating before.
- **Win rate** = wins / matches observed.
- **Correlation** shows whether two things move together. It doesn't show cause and effect.
- **Impact level** (high / moderate / low) is just a bucket of the performance drop. It says nothing about how serious the injury was medically.
""")
    st.subheader("Data preview")
    show_cols = [c for c in cols if c in data.columns]
    st.dataframe(data[show_cols].head(500), use_container_width=True, hide_index=True)
    st.caption("First 500 rows only.")
    st.download_button("Download filtered data (CSV)", data.to_csv(index=False).encode("utf-8"),
                       "footlens_filtered_data.csv", "text/csv")


    insight_box("Data quality note", "Results depend on which fields are recorded. Missing dates or ratings reduce the usable sample for some charts, and the before/during/after windows cover only the three matches supplied for each period.")


df = init()
data = sidebar_filters(df)

pages = [
    st.Page(home, title="Home", default=True),
    st.Page(rq1, title="Injury impact"),
    st.Page(rq2, title="Team absence"),
    st.Page(rq3, title="Player recovery"),
    st.Page(rq4, title="Injury clusters"),
    st.Page(rq5, title="Club impact"),
    st.Page(rq6, title="FIFA rating"),
    st.Page(rq7, title="Win probability"),
    st.Page(rq8, title="Age and recovery"),
    st.Page(tools, title="Tools"),
    st.Page(data_page, title="Data"),
]

pg = st.navigation(pages, position="top")
pg.run()
