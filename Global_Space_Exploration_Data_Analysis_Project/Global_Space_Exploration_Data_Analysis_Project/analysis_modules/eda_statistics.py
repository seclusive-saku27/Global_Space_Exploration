# =====================================================================
# FILE 3 : eda_statistics.py
# PURPOSE: Exploratory Data Analysis dashboard + real statistical tests.
# =====================================================================

import numpy as np
import pandas as pd
import plotly.express as px
from scipy import stats
import streamlit as st

from analysis_modules.data_loading import (
    get_column_groups, show_code, show_chart, kpi_cards, need_data,
    choose_dataset, run_operation,
)


# ---------------------------------------------------------------------
# PART A : CHART FUNCTIONS (each one is shown as code in the app)
# ---------------------------------------------------------------------

def make_histogram(df, column, bins):
    return px.histogram(df, x=column, nbins=bins, marginal="box", title="Histogram of " + column)


def make_boxplot(df, column, group_column):
    return px.box(df, x=group_column, y=column, title="Box plot of " + column + (" by " + group_column if group_column else ""))


def make_scatter(df, x_column, y_column, color_column):
    return px.scatter(df, x=x_column, y=y_column, color=color_column,
                      title=y_column + " vs " + x_column)


def make_line_trend(df, time_column, value_column, how):
    yearly = df.groupby(time_column)[value_column].agg(how).reset_index()
    return px.line(yearly, x=time_column, y=value_column, markers=True, title=how.capitalize() + " of " + value_column + " by " + time_column), yearly


def make_bar(df, category_column, value_column, how, top_n):
    summary = df.groupby(category_column)[value_column].agg(how).sort_values(ascending=False).head(top_n).reset_index()
    return px.bar(summary, x=category_column, y=value_column, title=how.capitalize() + " of " + value_column + " by " + category_column), summary


def make_pie(df, category_column, top_n):
    counts = df[category_column].value_counts().head(top_n).reset_index()
    counts.columns = [category_column, "count"]
    return px.pie(counts, names=category_column, values="count", title="Share of " + category_column), counts


def make_heatmap(df, columns):
    correlation = df[columns].corr()
    return px.imshow(correlation, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Correlation heatmap"), correlation


def make_pairwise(df, columns, color_column):
    return px.scatter_matrix(df, dimensions=columns, color=color_column, title="Pairwise comparison")


def make_distribution(df, column, group_column):
    return px.violin(df, y=column, x=group_column, box=True, title="Distribution (violin) of " + column)


# ---------------------------------------------------------------------
# PART B : FILTERS
# ---------------------------------------------------------------------

def apply_filters(df, groups):
    """Sidebar filters that change every chart on the EDA page."""
    st.sidebar.markdown("---")
    st.sidebar.subheader("🎛️ EDA filters")
    filtered = df
    if groups["categorical"]:
        filter_column = st.sidebar.selectbox("Filter by category column", ["(none)"] + groups["categorical"])
        if filter_column != "(none)":
            options = sorted(df[filter_column].dropna().astype(str).unique().tolist())
            chosen = st.sidebar.multiselect("Keep these values", options, default=options[:])
            filtered = filtered[filtered[filter_column].astype(str).isin(chosen)]
    if groups["numeric_all"]:
        range_column = st.sidebar.selectbox("Filter by numeric range", ["(none)"] + groups["numeric_all"])
        if range_column != "(none)":
            low, high = float(df[range_column].min()), float(df[range_column].max())
            if low < high:
                chosen_range = st.sidebar.slider("Range", low, high, (low, high))
                filtered = filtered[filtered[range_column].between(chosen_range[0], chosen_range[1])]
    return filtered


# ---------------------------------------------------------------------
# PART C : EDA PAGE
# ---------------------------------------------------------------------

def show_eda_page():
    st.title("📊 EDA Dashboard")
    need_data()
    df_full = choose_dataset("EDA dataset")
    groups = get_column_groups(df_full)
    df = apply_filters(df_full, groups)

    if len(df) == 0:
        st.error("The filters removed every row. Please relax the filters in the sidebar.")
        return
    kpi_cards([("Rows shown", f"{len(df):,}", f"{len(df) - len(df_full):+,} vs unfiltered" if len(df) != len(df_full) else None),
               ("Numeric columns", len(groups["numeric_all"]), None),
               ("Categorical columns", len(groups["categorical"]), None),
               ("Missing cells", f"{int(df.isna().sum().sum()):,}", None)])

    names = ["Histogram", "Box plot", "Scatter", "Trend / Line", "Bar", "Pie", "Heatmap", "Pairwise", "Distribution", "Category analysis", "Numeric analysis"]
    tabs = st.tabs(names)
    numeric, categorical, time_cols = groups["numeric_all"], groups["categorical"], groups["time"]

    with tabs[0]:
        if not numeric:
            st.warning("No numeric column, so a histogram cannot be drawn.")
        else:
            column = st.selectbox("Numeric column", numeric, key="h_col")
            bins = st.slider("Number of bins", 5, 100, 30)
            show_code("Histogram", make_histogram, "plotly.express → `px.histogram()`", "Show how often values fall in each range.",
                      [("nbins=bins", "number of bars"), ("marginal='box'", "adds a small box plot on top")])
            st.dataframe(df[[column]].head(5))
            show_chart(make_histogram(df, column, bins))
            st.info("Mean " + str(round(df[column].mean(), 2)) + ", median " + str(round(df[column].median(), 2))
                    + ". Skewness " + str(round(df[column].skew(), 2)) + " → "
                    + ("roughly symmetric" if abs(df[column].skew()) < 0.5 else "skewed"))

    with tabs[1]:
        if not numeric:
            st.warning("No numeric column for a box plot.")
        else:
            column = st.selectbox("Numeric column", numeric, key="b_col")
            group = st.selectbox("Group by (optional)", [None] + categorical, key="b_group")
            show_code("Box plot", make_boxplot, "plotly.express → `px.box()`", "Show median, spread and outliers.")
            show_chart(make_boxplot(df, column, group))

    with tabs[2]:
        if len(numeric) < 2:
            st.warning("A scatter plot needs at least 2 numeric columns.")
        else:
            x_column = st.selectbox("X axis", numeric, key="s_x")
            y_column = st.selectbox("Y axis", numeric, index=1, key="s_y")
            color = st.selectbox("Colour by (optional)", [None] + categorical, key="s_c")
            show_code("Scatter plot", make_scatter, "plotly.express → `px.scatter()`", "See the relationship between two numeric columns.")
            show_chart(make_scatter(df, x_column, y_column, color))
            st.info("Correlation between the two columns: " + str(round(df[x_column].corr(df[y_column]), 3)))

    with tabs[3]:
        if not time_cols or not groups["numeric"]:
            st.warning("A trend chart needs a date/year column and a numeric column. This dataset does not have both.")
        else:
            time_column = st.selectbox("Time column", time_cols)
            value_column = st.selectbox("Value", groups["numeric"], key="l_val")
            how = st.selectbox("Aggregate with", ["mean", "sum", "median", "count"], key="l_how")
            show_code("Line chart (trend)", make_line_trend, "pandas `groupby().agg()` + plotly `px.line()`", "Summarise the value per time period and draw it.",
                      [("df.groupby(time_column)[value_column].agg(how)", "one number per year/date")])
            figure, yearly = make_line_trend(df, time_column, value_column, how)
            show_chart(figure)
            st.dataframe(yearly)

    with tabs[4]:
        if not categorical or not numeric:
            st.warning("A bar chart needs a categorical column and a numeric column.")
        else:
            category = st.selectbox("Category", categorical, key="bar_cat")
            value = st.selectbox("Value", groups["numeric"] or numeric, key="bar_val")
            how = st.selectbox("Aggregate with", ["mean", "sum", "median", "count"], key="bar_how")
            top_n = st.slider("Show top N", 3, 30, 10, key="bar_n")
            show_code("Bar chart", make_bar, "pandas `groupby()` + plotly `px.bar()`", "Compare categories.")
            figure, summary = make_bar(df, category, value, how, top_n)
            show_chart(figure)
            st.dataframe(summary)

    with tabs[5]:
        if not categorical:
            st.warning("A pie chart needs a categorical column.")
        else:
            category = st.selectbox("Category", categorical, key="pie_cat")
            top_n = st.slider("Show top N", 2, 15, 8, key="pie_n")
            show_code("Pie chart", make_pie, "pandas `value_counts()` + plotly `px.pie()`", "Show each category's share of the rows.")
            figure, counts = make_pie(df, category, top_n)
            show_chart(figure)
            st.dataframe(counts)

    with tabs[6]:
        if len(numeric) < 2:
            st.warning("A heatmap needs at least 2 numeric columns.")
        else:
            show_code("Correlation heatmap", make_heatmap, "pandas `df.corr()` + plotly `px.imshow()`", "Colour-code how strongly numeric columns move together.")
            figure, correlation = make_heatmap(df, numeric)
            show_chart(figure)
            pairs = correlation.where(np.triu(np.ones(correlation.shape), k=1).astype(bool)).stack().reset_index()
            pairs.columns = ["Column A", "Column B", "Correlation"]
            pairs["Strength"] = pairs["Correlation"].abs()
            st.markdown("**Strongest relationships**")
            st.dataframe(pairs.sort_values("Strength", ascending=False).head(10).drop(columns="Strength"))

    with tabs[7]:
        if len(numeric) < 2:
            st.warning("Pairwise plots need at least 2 numeric columns.")
        else:
            chosen = st.multiselect("Columns (2-5)", numeric, default=numeric[:4], key="pair_cols")
            color = st.selectbox("Colour by (optional)", [None] + categorical, key="pair_color")
            if len(chosen) >= 2:
                show_code("Pairwise comparison", make_pairwise, "plotly.express → `px.scatter_matrix()`", "Draw every pair of chosen columns.")
                sample = df.sample(min(len(df), 1500), random_state=1)
                show_chart(make_pairwise(sample, chosen[:5], color))
                st.caption("A random sample of up to 1,500 rows is drawn to keep the chart fast.")

    with tabs[8]:
        if not numeric:
            st.warning("No numeric column.")
        else:
            column = st.selectbox("Numeric column", numeric, key="d_col")
            group = st.selectbox("Split by (optional)", [None] + categorical, key="d_group")
            show_code("Distribution plot", make_distribution, "plotly.express → `px.violin()`", "Show the full shape of the distribution.")
            show_chart(make_distribution(df, column, group))

    with tabs[9]:
        if not categorical:
            st.warning("No categorical column found.")
        else:
            category = st.selectbox("Categorical column", categorical, key="cat_col")
            counts = run_operation("Count each category", count_categories, "pandas → `value_counts()`", "Count rows per category.", df[[category]], (df, category))
            st.info("Most common: **" + str(counts.iloc[0]["Value"]) + "** (" + str(counts.iloc[0]["Percent"]) + "% of rows). Distinct values: " + str(len(counts)))
            if len(categorical) >= 2:
                other = st.selectbox("Cross with another column", [c for c in categorical if c != category], key="cat_other")
                table = pd.crosstab(df[category], df[other])
                if table.shape[0] <= 40 and table.shape[1] <= 40:
                    st.dataframe(table)
                    show_chart(px.imshow(table, text_auto=True, title=category + " × " + other))
                else:
                    st.info("Too many combinations to display as a table.")

    with tabs[10]:
        if not numeric:
            st.warning("No numeric column found.")
        else:
            summary = run_operation("Summary of every numeric column", summarise_numeric, "pandas → `agg()`", "Min, max, mean, median and spread for each numeric column.", df[numeric], (df, numeric))
            widest = summary["Std deviation"].idxmax()
            st.info("The column with the largest spread (by raw units) is **" + str(widest) + "**.")


def count_categories(df, column):
    counts = df[column].value_counts().reset_index()
    counts.columns = ["Value", "Count"]
    counts["Percent"] = (counts["Count"] / counts["Count"].sum() * 100).round(2)
    return counts.head(30)


def summarise_numeric(df, columns):
    summary = df[columns].agg(["min", "max", "mean", "median", "std"]).T
    summary.columns = ["Min", "Max", "Mean", "Median", "Std deviation"]
    return summary.round(3)


# ---------------------------------------------------------------------
# PART D : STATISTICS PAGE (real tests with scipy)
# ---------------------------------------------------------------------

def descriptive_table(df, columns):
    table = df[columns].describe().T
    table["median"] = df[columns].median()
    table["mode"] = [df[c].mode().iloc[0] if len(df[c].mode()) else np.nan for c in columns]
    table["skewness"] = df[columns].skew()
    table["kurtosis"] = df[columns].kurt()
    return table.round(3)


def normality_tests(df, columns):
    rows = []
    for column in columns:
        values = df[column].dropna()
        if len(values) < 8 or values.nunique() < 3:
            continue
        sample = values.sample(min(len(values), 5000), random_state=1)
        statistic, p_value = stats.shapiro(sample)
        rows.append({"Column": column, "Shapiro statistic": round(statistic, 4), "p-value": round(p_value, 6),
                     "Looks normal?": "Yes" if p_value > 0.05 else "No"})
    return pd.DataFrame(rows, columns=["Column", "Shapiro statistic", "p-value", "Looks normal?"])


def correlation_test(df, column_a, column_b):
    clean = df[[column_a, column_b]].dropna()
    pearson_r, pearson_p = stats.pearsonr(clean[column_a], clean[column_b])
    spearman_r, spearman_p = stats.spearmanr(clean[column_a], clean[column_b])
    return pd.DataFrame({"Test": ["Pearson", "Spearman"], "Correlation": [round(pearson_r, 4), round(spearman_r, 4)],
                         "p-value": [round(pearson_p, 6), round(spearman_p, 6)]})


def group_difference_test(df, number_column, group_column):
    groups_of_values = [g[number_column].dropna().values for _, g in df.groupby(group_column) if g[number_column].notna().sum() > 1]
    if len(groups_of_values) < 2:
        return None
    if len(groups_of_values) == 2:
        statistic, p_value = stats.ttest_ind(groups_of_values[0], groups_of_values[1], equal_var=False)
        name = "t-test (2 groups)"
    else:
        statistic, p_value = stats.f_oneway(*groups_of_values)
        name = "ANOVA (" + str(len(groups_of_values)) + " groups)"
    return name, statistic, p_value


def chi_square_test(df, column_a, column_b):
    table = pd.crosstab(df[column_a], df[column_b])
    chi2, p_value, degrees, expected = stats.chi2_contingency(table)
    return chi2, p_value, degrees


def confidence_interval(df, column):
    values = df[column].dropna()
    low, high = stats.t.interval(0.95, len(values) - 1, loc=values.mean(), scale=stats.sem(values))
    return values.mean(), low, high


def show_statistics_page():
    st.title("🧮 Statistics")
    need_data()
    df = choose_dataset("Statistics dataset")
    groups = get_column_groups(df)
    numeric, categorical = groups["numeric_all"], groups["categorical"]
    if len(df) < 8:
        st.error("At least 8 rows are needed for meaningful statistics.")
        return

    tabs = st.tabs(["Descriptive", "Correlation", "Distribution", "Normality test", "Group comparison", "Chi-square", "Confidence interval"])

    with tabs[0]:
        if not numeric:
            st.warning("No numeric columns, so descriptive statistics cannot be calculated.")
        else:
            table = run_operation("Descriptive statistics", descriptive_table, "pandas → `describe()`, `median()`, `mode()`, `skew()`, `kurt()`",
                                  "Summarise every numeric column in one table.", df[numeric], (df, numeric),
                                  [("df[columns].describe()", "count, mean, std, min, quartiles, max"),
                                   ("skew()", "positive = long right tail, negative = long left tail")])
            st.info("Highest average: **" + str(table["mean"].idxmax()) + "** (" + str(table["mean"].max()) + ").")

    with tabs[1]:
        if len(numeric) < 2:
            st.warning("Correlation needs at least 2 numeric columns.")
        else:
            show_code("Correlation matrix", make_heatmap, "pandas `corr()`", "Measure how strongly columns move together (-1 to +1).")
            figure, matrix = make_heatmap(df, numeric)
            show_chart(figure)
            a = st.selectbox("Column A", numeric, key="cor_a")
            b = st.selectbox("Column B", [c for c in numeric if c != a], key="cor_b")
            result = run_operation("Correlation significance test", correlation_test, "scipy.stats → `pearsonr()`, `spearmanr()`",
                                   "Check whether a correlation is real or just chance.", df[[a, b]], (df, a, b))
            p_value = result.iloc[0]["p-value"]
            st.info("Correlation " + str(result.iloc[0]["Correlation"]) + ", p-value " + str(p_value) + " → "
                    + ("a statistically significant relationship." if p_value < 0.05 else "no significant relationship (could be chance)."))

    with tabs[2]:
        if not numeric:
            st.warning("No numeric columns.")
        else:
            table = descriptive_table(df, numeric)[["mean", "median", "std", "skewness", "kurtosis"]]
            table["Shape"] = ["roughly symmetric" if abs(s) < 0.5 else ("right-skewed" if s > 0 else "left-skewed") for s in table["skewness"]]
            st.dataframe(table)
            column = st.selectbox("Column to plot", numeric, key="dist_col")
            show_chart(make_histogram(df, column, 30))

    with tabs[3]:
        if not numeric:
            st.warning("No numeric columns.")
        else:
            table = run_operation("Normality test (Shapiro-Wilk)", normality_tests, "scipy.stats → `shapiro()`", "Check if a column follows a bell-shaped (normal) distribution.", df[numeric], (df, numeric))
            if len(table) == 0:
                st.warning("Not enough varied values for a normality test.")
            else:
                st.info("p-value above 0.05 = the column looks normal. Normal columns: " + (", ".join(table[table["Looks normal?"] == "Yes"]["Column"]) or "none") + ".")

    with tabs[4]:
        if not numeric or not categorical:
            st.warning("This test needs one numeric and one categorical column.")
        else:
            number = st.selectbox("Numeric column", groups["numeric"] or numeric, key="gd_num")
            group = st.selectbox("Group column", [c for c in categorical if df[c].nunique() <= 30] or categorical, key="gd_grp")
            result = group_difference_test(df, number, group)
            show_code("Group comparison", group_difference_test, "scipy.stats → `ttest_ind()`, `f_oneway()`", "Test if the average differs between groups.")
            if result is None:
                st.warning("Not enough groups with at least 2 values.")
            else:
                name, statistic, p_value = result
                st.dataframe(pd.DataFrame({"Test": [name], "Statistic": [round(statistic, 4)], "p-value": [round(p_value, 6)]}))
                st.info("p-value " + str(round(p_value, 4)) + " → " + ("the average of **" + number + "** differs between **" + group + "** groups."
                        if p_value < 0.05 else "no significant difference in **" + number + "** between **" + group + "** groups."))
                show_chart(make_boxplot(df, number, group))

    with tabs[5]:
        usable = [c for c in categorical if 2 <= df[c].nunique() <= 30]
        if len(usable) < 2:
            st.warning("Chi-square needs two categorical columns with 2-30 values each.")
        else:
            a = st.selectbox("Category A", usable, key="chi_a")
            b = st.selectbox("Category B", [c for c in usable if c != a], key="chi_b")
            show_code("Chi-square test", chi_square_test, "pandas `crosstab()` + scipy.stats `chi2_contingency()`", "Test if two categories are related.")
            chi2, p_value, degrees = chi_square_test(df, a, b)
            st.dataframe(pd.DataFrame({"Chi-square": [round(chi2, 3)], "Degrees of freedom": [degrees], "p-value": [round(p_value, 6)]}))
            st.info("p-value " + str(round(p_value, 4)) + " → " + ("**" + a + "** and **" + b + "** appear related." if p_value < 0.05 else "no evidence that **" + a + "** and **" + b + "** are related."))

    with tabs[6]:
        if not numeric:
            st.warning("No numeric columns.")
        else:
            column = st.selectbox("Numeric column", numeric, key="ci_col")
            show_code("95% confidence interval", confidence_interval, "scipy.stats → `t.interval()`", "A range that likely contains the true average.")
            mean, low, high = confidence_interval(df, column)
            st.dataframe(pd.DataFrame({"Mean": [round(mean, 3)], "Lower 95%": [round(low, 3)], "Upper 95%": [round(high, 3)]}))
            st.info("We are 95% confident the true average of **" + column + "** is between " + str(round(low, 2)) + " and " + str(round(high, 2)) + ".")
