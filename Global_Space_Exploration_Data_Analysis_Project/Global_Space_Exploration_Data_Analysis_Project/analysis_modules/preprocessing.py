# =====================================================================
# FILE 2 : preprocessing.py
# PURPOSE: Clean and prepare a SEPARATE working copy of the data and
#          show a full BEFORE vs AFTER comparison for every step.
# =====================================================================

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analysis_modules.data_loading import (
    get_column_groups, detect_column_kind, show_code, show_chart, kpi_cards,
    percent_change, need_data, get_original, get_working, is_text_column,
)


# ---------------------------------------------------------------------
# PART A : MEASURING A DATASET (used for before / after numbers)
# ---------------------------------------------------------------------

def find_outlier_limits(series):
    """IQR rule: values far outside the middle 50% are outliers."""
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def count_outliers(df):
    """Number of outlier values in every numeric column."""
    counts = {}
    for column in get_column_groups(df)["numeric"]:
        values = df[column].dropna()
        if len(values) < 4:
            continue
        lower, upper = find_outlier_limits(values)
        counts[column] = int(((values < lower) | (values > upper)).sum())
    return counts


def dataset_metrics(df):
    """The key numbers we compare before and after cleaning."""
    groups = get_column_groups(df)
    return {
        "Total records": len(df),
        "Total columns": df.shape[1],
        "Missing values": int(df.isna().sum().sum()),
        "Duplicate records": int(df.duplicated().sum()),
        "Outlier values": int(sum(count_outliers(df).values())),
        "Numeric columns": len(groups["numeric_all"]),
        "Categorical columns": len(groups["categorical"]),
    }


# ---------------------------------------------------------------------
# PART B : THE CLEANING STEPS
# Every step takes a DataFrame and returns (new_df, details_table, message)
# ---------------------------------------------------------------------

def step_strip_spaces(df, options):
    new_df = df.copy()
    changed_cells = {}
    for column in new_df.columns:
        if is_text_column(new_df[column]):
            before = new_df[column]
            # split() + join() removes leading, trailing and repeated spaces
            new_df[column] = before.map(lambda v: " ".join(v.split()) if isinstance(v, str) else v)
            changed = int(((before != new_df[column]) & before.notna()).sum())
            if changed > 0:
                changed_cells[column] = changed
    details = pd.DataFrame({"Column": list(changed_cells.keys()), "Cells fixed": list(changed_cells.values())})
    message = ("Fixed extra spaces in " + str(sum(changed_cells.values())) + " cells."
               if changed_cells else "No extra spaces were found, so nothing changed.")
    return new_df, details, message


def step_fix_inconsistent(df, options):
    new_df = df.copy()
    fixes = []
    for column in new_df.columns:
        series = new_df[column]
        if not is_text_column(series) or series.nunique() > 200:
            continue
        # group spelling variants such as "usa", "USA", " Usa" by a lowercase key
        keys = series.map(lambda v: v.lower().strip() if isinstance(v, str) else v)
        for key in keys.dropna().unique():
            variants = series[keys == key].value_counts()
            if len(variants) > 1:
                standard = variants.index[0]            # most common spelling wins
                new_df.loc[keys == key, column] = standard
                fixes.append({"Column": column, "Variants found": ", ".join(map(str, variants.index)),
                              "Standardised to": standard})
    details = pd.DataFrame(fixes, columns=["Column", "Variants found", "Standardised to"])
    message = ("Standardised " + str(len(fixes)) + " inconsistent value group(s)."
               if fixes else "No inconsistent spellings/cases were found, so nothing changed.")
    return new_df, details, message


def step_convert_types(df, options):
    new_df = df.copy()
    rows = []
    for column in new_df.columns:
        kind = detect_column_kind(new_df[column], column)
        old_type = str(new_df[column].dtype)
        if kind == "numeric_text":
            cleaned = new_df[column].astype(str).str.replace(r"[\$€£%,\s]", "", regex=True)
            new_df[column] = pd.to_numeric(cleaned, errors="coerce")
        elif kind == "datetime_text":
            new_df[column] = pd.to_datetime(new_df[column], errors="coerce")
        else:
            continue
        invalid = int(new_df[column].isna().sum() - df[column].isna().sum())
        rows.append({"Column": column, "Old type": old_type, "New type": str(new_df[column].dtype),
                     "Invalid values turned into missing": invalid})
    details = pd.DataFrame(rows, columns=["Column", "Old type", "New type", "Invalid values turned into missing"])
    message = ("Converted " + str(len(rows)) + " column(s) to the correct data type."
               if rows else "All columns already have suitable data types, so nothing changed.")
    return new_df, details, message


def step_handle_missing(df, options):
    new_df = df.copy()
    rows = []
    # 1) drop columns that are mostly empty
    for column in list(new_df.columns):
        missing_percent = new_df[column].isna().mean() * 100
        if missing_percent > options["drop_column_percent"]:
            new_df = new_df.drop(columns=[column])
            rows.append({"Column": column, "Missing": int(df[column].isna().sum()), "Action": "column dropped (too many missing)"})
    groups = get_column_groups(new_df)
    # 2) numeric columns
    for column in groups["numeric_all"]:
        count = int(new_df[column].isna().sum())
        if count == 0:
            continue
        method = options["numeric_method"]
        if method == "Median":
            new_df[column] = new_df[column].fillna(new_df[column].median())
        elif method == "Mean":
            new_df[column] = new_df[column].fillna(new_df[column].mean())
        elif method == "Zero":
            new_df[column] = new_df[column].fillna(0)
        else:
            new_df = new_df[new_df[column].notna()]
        rows.append({"Column": column, "Missing": count, "Action": "numeric: " + method})
    # 3) text columns
    for column in new_df.columns:
        if not is_text_column(new_df[column]):
            continue
        count = int(new_df[column].isna().sum())
        if count == 0:
            continue
        method = options["text_method"]
        if method == "Most frequent value":
            new_df[column] = new_df[column].fillna(new_df[column].mode().iloc[0])
        elif method == "Unknown":
            new_df[column] = new_df[column].fillna("Unknown")
        else:
            new_df = new_df[new_df[column].notna()]
        rows.append({"Column": column, "Missing": count, "Action": "text: " + method})
    details = pd.DataFrame(rows, columns=["Column", "Missing", "Action"])
    message = ("Handled missing values in " + str(len(rows)) + " column(s)."
               if rows else "There were no missing values, so nothing changed.")
    return new_df, details, message


def step_remove_duplicates(df, options):
    duplicate_mask = df.duplicated()
    new_df = df.drop_duplicates()
    details = df[duplicate_mask].head(20)
    message = ("Removed " + str(int(duplicate_mask.sum())) + " duplicate row(s) (the first copy is kept)."
               if duplicate_mask.sum() > 0 else "No duplicate rows were found, so nothing changed.")
    return new_df, details, message


def step_treat_outliers(df, options):
    new_df = df.copy()
    rows = []
    method = options["outlier_method"]
    numeric_columns = get_column_groups(new_df)["numeric"]
    keep_mask = pd.Series(True, index=new_df.index)
    for column in numeric_columns:
        values = new_df[column].dropna()
        if len(values) < 4:
            continue
        lower, upper = find_outlier_limits(values)
        is_outlier = (new_df[column] < lower) | (new_df[column] > upper)
        count = int(is_outlier.sum())
        rows.append({"Column": column, "Lower limit": round(lower, 3), "Upper limit": round(upper, 3), "Outliers found": count})
        if count > 0 and method == "Cap at limits":
            new_df[column] = new_df[column].clip(lower, upper)
        elif count > 0 and method == "Remove rows":
            keep_mask = keep_mask & ~is_outlier
    if method == "Remove rows":
        new_df = new_df[keep_mask]
    details = pd.DataFrame(rows, columns=["Column", "Lower limit", "Upper limit", "Outliers found"])
    total = int(details["Outliers found"].sum()) if len(details) else 0
    if total == 0:
        message = "No outliers were found with the IQR rule, so no values were changed."
    elif method == "Keep (only detect)":
        message = str(total) + " outlier value(s) detected and kept unchanged."
    elif method == "Cap at limits":
        message = str(total) + " outlier value(s) were capped to the nearest limit."
    else:
        message = "Rows containing outliers were removed (" + str(len(df) - len(new_df)) + " rows)."
    return new_df, details, message


def step_engineer_features(df, options):
    new_df = df.copy()
    groups = get_column_groups(new_df)
    created = []
    # date parts from real date columns
    for column in groups["datetime"]:
        new_df[column + "_year"] = new_df[column].dt.year
        new_df[column + "_month"] = new_df[column].dt.month
        new_df[column + "_dayofweek"] = new_df[column].dt.dayofweek
        created += [column + "_year", column + "_month", column + "_dayofweek"]
    # decade from year columns
    for column in groups["year"]:
        new_df[column + "_decade"] = (new_df[column] // 10 * 10).astype(int)
        created.append(column + "_decade")
    # count items in "A, B, C" style columns
    for column in groups["list_text"]:
        new_df[column + "_count"] = new_df[column].map(lambda v: len(str(v).split(",")) if pd.notna(v) else 0)
        created.append(column + "_count")
    # ratio of two chosen numeric columns
    top, bottom = options.get("ratio_top"), options.get("ratio_bottom")
    if top and bottom and top in new_df.columns and bottom in new_df.columns and top != bottom:
        new_name = top + "_per_" + bottom
        new_df[new_name] = new_df[top] / new_df[bottom].replace(0, np.nan)
        created.append(new_name)
    # Low / Medium / High groups for a chosen numeric column
    bin_column = options.get("bin_column")
    if bin_column and bin_column in new_df.columns:
        new_name = bin_column + "_level"
        try:
            new_df[new_name] = pd.qcut(new_df[bin_column], 3, labels=["Low", "Medium", "High"]).astype(str)
            created.append(new_name)
        except ValueError:
            pass   # not enough different values to make 3 groups
    rows = []
    for name in created:
        rows.append({"New column": name, "Type": str(new_df[name].dtype), "Example values": ", ".join(map(str, new_df[name].head(3).tolist()))})
    details = pd.DataFrame(rows, columns=["New column", "Type", "Example values"])
    message = ("Created " + str(len(created)) + " new column(s)." if created else "No new features could be created for this dataset.")
    return new_df, details, message


def step_select_features(df, options):
    new_df = df.copy()
    rows = []
    groups = get_column_groups(new_df)
    # constant columns carry no information
    if options["drop_constant"]:
        for column in list(new_df.columns):
            if new_df[column].nunique(dropna=False) <= 1:
                new_df = new_df.drop(columns=[column])
                rows.append({"Column": column, "Reason": "constant (only one value)"})
    # identifier columns (almost every value is different)
    if options["drop_identifier"]:
        for column in groups["identifier"]:
            if column in new_df.columns:
                new_df = new_df.drop(columns=[column])
                rows.append({"Column": column, "Reason": "identifier-like text (unique for almost every row)"})
    # one of two numeric columns that are almost identical
    if options["drop_correlated"]:
        numeric_columns = get_column_groups(new_df)["numeric"]
        if len(numeric_columns) >= 2:
            correlation = new_df[numeric_columns].corr().abs()
            for i, first in enumerate(numeric_columns):
                for second in numeric_columns[i + 1:]:
                    if first in new_df.columns and second in new_df.columns and correlation.loc[first, second] > 0.95:
                        new_df = new_df.drop(columns=[second])
                        rows.append({"Column": second, "Reason": "correlation above 0.95 with " + first})
    details = pd.DataFrame(rows, columns=["Column", "Reason"])
    message = ("Dropped " + str(len(rows)) + " column(s)." if rows else "No columns needed to be dropped, so nothing changed.")
    return new_df, details, message


STEPS = [
    ("1. Remove extra spaces", "strip_spaces", step_strip_spaces, "pandas → `Series.map()`, `str.split()`", "Remove leading/trailing/double spaces so 'USA ' and 'USA' match."),
    ("2. Fix inconsistent values", "fix_inconsistent", step_fix_inconsistent, "pandas → `Series.value_counts()`, `DataFrame.loc`", "Make different spellings or letter cases of the same word identical."),
    ("3. Convert data types", "convert_types", step_convert_types, "pandas → `pd.to_numeric()`, `pd.to_datetime()`", "Turn numbers/dates stored as text into real numbers/dates."),
    ("4. Handle missing values", "missing", step_handle_missing, "pandas → `fillna()`, `median()`, `mode()`, `drop()`", "Fill or remove empty cells."),
    ("5. Remove duplicates", "duplicates", step_remove_duplicates, "pandas → `duplicated()`, `drop_duplicates()`", "Delete repeated rows."),
    ("6. Treat outliers", "outliers", step_treat_outliers, "pandas → `quantile()`, `clip()`", "Find unusually extreme values with the IQR rule and treat them."),
    ("7. Feature engineering", "features", step_engineer_features, "pandas → `dt.year`, `pd.qcut()`, arithmetic on columns", "Create new helpful columns from existing ones."),
    ("8. Feature selection", "selection", step_select_features, "pandas → `nunique()`, `corr()`, `drop()`", "Remove columns that add no useful information."),
]


# ---------------------------------------------------------------------
# PART C : RUN ALL STEPS ON THE WORKING COPY
# ---------------------------------------------------------------------

def run_pipeline(original_df, options, enabled):
    """Run the chosen steps in order. The original table is never touched."""
    current = original_df.copy()
    log = []
    progress = st.progress(0.0, text="Starting preprocessing...")
    for number, (title, key, function, library, purpose) in enumerate(STEPS):
        before_metrics = dataset_metrics(current)
        before_preview = current.head(5)
        if enabled[key]:
            new_df, details, message = function(current, options)
        else:
            new_df, details, message = current, pd.DataFrame(), "This step was switched off."
        log.append({"title": title, "function": function, "library": library, "purpose": purpose,
                    "enabled": enabled[key], "before_preview": before_preview, "after_preview": new_df.head(5),
                    "details": details, "message": message,
                    "before_metrics": before_metrics, "after_metrics": dataset_metrics(new_df)})
        current = new_df
        progress.progress((number + 1) / len(STEPS), text="Finished: " + title)
    progress.empty()
    return current.reset_index(drop=True), log


# ---------------------------------------------------------------------
# PART D : BEFORE vs AFTER VIEWS
# ---------------------------------------------------------------------

def make_metric_table(before_metrics, after_metrics):
    rows = []
    for name in before_metrics:
        before, after = before_metrics[name], after_metrics[name]
        rows.append({"Metric": name, "Before": before, "After": after, "Change": after - before,
                     "% change": percent_change(before, after)})
    return pd.DataFrame(rows)


def make_distribution_figure(before_df, after_df, column):
    figure = go.Figure()
    figure.add_trace(go.Histogram(x=before_df[column], name="Before", opacity=0.6))
    figure.add_trace(go.Histogram(x=after_df[column], name="After", opacity=0.6))
    figure.update_layout(barmode="overlay", title="Distribution of " + column + ": before vs after")
    return figure


def make_boxplot_figure(before_df, after_df, column):
    figure = go.Figure()
    figure.add_trace(go.Box(y=before_df[column], name="Before"))
    figure.add_trace(go.Box(y=after_df[column], name="After"))
    figure.update_layout(title="Box plot of " + column + ": before vs after")
    return figure


def make_statistics_comparison(before_df, after_df, column):
    before_stats = before_df[column].describe()
    after_stats = after_df[column].describe()
    table = pd.DataFrame({"Before": before_stats, "After": after_stats})
    table["Difference"] = table["After"] - table["Before"]
    return table


def show_step_tab(entry):
    st.markdown("**Purpose:** " + entry["purpose"])
    if not entry["enabled"]:
        st.info("This step was switched off, so the data passed through unchanged.")
        return
    show_code(entry["title"], entry["function"], entry["library"], entry["purpose"])
    left, right = st.columns(2)
    left.markdown("**Input preview (before this step)**")
    left.dataframe(entry["before_preview"])
    right.markdown("**Output preview (after this step)**")
    right.dataframe(entry["after_preview"])
    st.markdown("**What the code found / changed**")
    if len(entry["details"]) > 0:
        st.dataframe(entry["details"])
    st.markdown("**Before vs after for this step**")
    st.dataframe(make_metric_table(entry["before_metrics"], entry["after_metrics"]))
    st.success("💡 Interpretation: " + entry["message"])


def show_page():
    st.title("🧹 Preprocessing & Cleaning (Before vs After)")
    need_data()
    original = get_original()
    groups = get_column_groups(original)
    st.write("All changes are made on a **separate working copy**. Your original data stays untouched.")

    # ---- options form ----
    with st.form("preprocess_form"):
        st.subheader("Choose what to run")
        c1, c2, c3 = st.columns(3)
        enabled = {}
        with c1:
            enabled["strip_spaces"] = st.checkbox("Remove extra spaces", True)
            enabled["fix_inconsistent"] = st.checkbox("Fix inconsistent values", True)
            enabled["convert_types"] = st.checkbox("Convert data types", True)
            enabled["missing"] = st.checkbox("Handle missing values", True)
            numeric_method = st.selectbox("Numeric missing values →", ["Median", "Mean", "Zero", "Drop rows"])
            text_method = st.selectbox("Text missing values →", ["Most frequent value", "Unknown", "Drop rows"])
            drop_percent = st.slider("Drop columns with more than this % missing", 10, 100, 60)
        with c2:
            enabled["duplicates"] = st.checkbox("Remove duplicate rows", True)
            enabled["outliers"] = st.checkbox("Treat outliers (IQR rule)", True)
            outlier_method = st.selectbox("Outlier treatment", ["Cap at limits", "Remove rows", "Keep (only detect)"])
            enabled["features"] = st.checkbox("Feature engineering", True)
            ratio_top = st.selectbox("Optional ratio: top column", [None] + groups["numeric"])
            ratio_bottom = st.selectbox("Optional ratio: bottom column", [None] + groups["numeric"])
            bin_column = st.selectbox("Optional Low/Medium/High groups for", [None] + groups["numeric"])
        with c3:
            enabled["selection"] = st.checkbox("Feature selection", True)
            drop_constant = st.checkbox("Drop constant columns", True)
            drop_correlated = st.checkbox("Drop highly correlated numeric columns (>0.95)", True)
            drop_identifier = st.checkbox("Drop identifier-like text columns", False)
        submitted = st.form_submit_button("🚀 Run preprocessing")

    if submitted:
        options = {"numeric_method": numeric_method, "text_method": text_method, "drop_column_percent": drop_percent,
                   "outlier_method": outlier_method, "ratio_top": ratio_top, "ratio_bottom": ratio_bottom,
                   "bin_column": bin_column, "drop_constant": drop_constant, "drop_correlated": drop_correlated,
                   "drop_identifier": drop_identifier}
        working, log = run_pipeline(original, options, enabled)
        st.session_state["working_df"] = working
        st.session_state["pipeline_log"] = log

    log = st.session_state.get("pipeline_log")
    if log is None:
        st.info("Press **Run preprocessing** to clean the working copy. Until then the working copy equals the original.")
        return

    working = get_working()
    st.header("Step-by-step results")
    tabs = st.tabs([entry["title"] for entry in log])
    for tab, entry in zip(tabs, log):
        with tab:
            show_step_tab(entry)

    # ---- overall comparison ----
    st.header("Overall BEFORE vs AFTER comparison")
    before_metrics = dataset_metrics(original)
    after_metrics = dataset_metrics(working)
    cards = []
    for name in ["Total records", "Total columns", "Missing values", "Duplicate records", "Outlier values"]:
        delta = after_metrics[name] - before_metrics[name]
        cards.append((name, f"{after_metrics[name]:,}", f"{delta:+,} ({percent_change(before_metrics[name], after_metrics[name])})"))
    kpi_cards(cards)
    st.caption("Big number = AFTER value. Small arrow = change compared with the original (BEFORE).")

    comparison = make_metric_table(before_metrics, after_metrics)
    st.dataframe(comparison)

    chart_data = comparison.melt(id_vars="Metric", value_vars=["Before", "After"], var_name="Stage", value_name="Count")
    show_chart(px.bar(chart_data, x="Metric", y="Count", color="Stage", barmode="group", title="Key counts before vs after"))

    added = [c for c in working.columns if c not in original.columns]
    removed = [c for c in original.columns if c not in working.columns]
    st.markdown("**New columns:** " + (", ".join(added) if added else "none") + "  \n**Removed columns:** " + (", ".join(removed) if removed else "none"))

    st.subheader("Dataset previews side by side")
    left, right = st.columns(2)
    left.markdown("**Original**")
    left.dataframe(original.head(10))
    right.markdown("**Processed**")
    right.dataframe(working.head(10))

    common_numeric = [c for c in groups["numeric"] if c in working.columns and pd.api.types.is_numeric_dtype(working[c])]
    if common_numeric:
        st.subheader("Distribution and statistics comparison")
        column = st.selectbox("Numeric column to compare", common_numeric)
        c1, c2 = st.columns(2)
        with c1:
            show_chart(make_distribution_figure(original, working, column))
        with c2:
            show_chart(make_boxplot_figure(original, working, column))
        st.dataframe(make_statistics_comparison(original, working, column))
        if original[column].equals(working[column]):
            st.info("This column was not changed by preprocessing, so both sides are identical.")
    else:
        st.info("No numeric columns are available for distribution comparison.")

    st.download_button("⬇️ Download processed dataset (CSV)", working.to_csv(index=False).encode("utf-8"), "processed_dataset.csv", "text/csv")
