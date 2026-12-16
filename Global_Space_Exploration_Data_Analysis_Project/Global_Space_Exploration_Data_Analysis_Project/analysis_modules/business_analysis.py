# =====================================================================
# FILE 4 : business_analysis.py
# PURPOSE: Profit & loss analysis (when revenue/expense data exists) and
#          budget/cost analysis (when only cost data exists).
#          Financial values are NEVER modified or assumed.
# =====================================================================

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analysis_modules.data_loading import (
    get_column_groups, find_business_columns, show_code, show_chart, kpi_cards,
    percent_change, need_data, get_original, get_working, run_operation,
)


# ---------------------------------------------------------------------
# PART A : PROFIT & LOSS CALCULATIONS
# ---------------------------------------------------------------------

def add_profit_columns(df, revenue_column, expense_column, profit_column):
    """Row-level profit = revenue - expense (or use the existing profit column)."""
    result = df.copy()
    if revenue_column and expense_column:
        result["Profit (calculated)"] = result[revenue_column] - result[expense_column]
    elif profit_column:
        result["Profit (calculated)"] = result[profit_column]
    result["Result"] = result["Profit (calculated)"].apply(lambda v: "Profit" if v > 0 else ("Loss" if v < 0 else "Break-even"))
    return result


def calculate_pl_totals(df, revenue_column, expense_column, profit_column):
    """Total revenue, expenses, profit, losses and margin."""
    data = add_profit_columns(df, revenue_column, expense_column, profit_column)
    totals = {}
    if revenue_column:
        totals["Total revenue"] = data[revenue_column].sum()
    if expense_column:
        totals["Total expenses"] = data[expense_column].sum()
    totals["Net profit"] = data["Profit (calculated)"].sum()
    totals["Total profit (profitable rows)"] = data.loc[data["Profit (calculated)"] > 0, "Profit (calculated)"].sum()
    totals["Total loss (losing rows)"] = data.loc[data["Profit (calculated)"] < 0, "Profit (calculated)"].sum()
    totals["Profitable rows"] = int((data["Profit (calculated)"] > 0).sum())
    totals["Losing rows"] = int((data["Profit (calculated)"] < 0).sum())
    if revenue_column and data[revenue_column].sum() != 0:
        totals["Profit margin %"] = round(totals["Net profit"] / data[revenue_column].sum() * 100, 2)
    return totals


def profit_by_category(df, category_column, revenue_column, expense_column, profit_column):
    data = add_profit_columns(df, revenue_column, expense_column, profit_column)
    columns = [c for c in [revenue_column, expense_column] if c] + ["Profit (calculated)"]
    summary = data.groupby(category_column)[columns].sum().reset_index()
    return summary.sort_values("Profit (calculated)", ascending=False)


def profit_by_time(df, time_column, revenue_column, expense_column, profit_column, period):
    data = add_profit_columns(df, revenue_column, expense_column, profit_column)
    if pd.api.types.is_datetime64_any_dtype(data[time_column]):
        data["Period"] = data[time_column].dt.to_period("M" if period == "Month" else "Y").astype(str)
    else:
        data["Period"] = data[time_column]
    columns = [c for c in [revenue_column, expense_column] if c] + ["Profit (calculated)"]
    return data.groupby("Period")[columns].sum().reset_index()


# ---------------------------------------------------------------------
# PART B : BUDGET / COST ANALYSIS (used when there is no revenue)
# ---------------------------------------------------------------------

def budget_totals(df, cost_column, duration_column, outcome_column):
    totals = {"Total spending": df[cost_column].sum(), "Average per record": df[cost_column].mean(),
              "Median per record": df[cost_column].median(), "Highest single record": df[cost_column].max(),
              "Lowest single record": df[cost_column].min()}
    if duration_column:
        totals["Average cost per day"] = (df[cost_column] / df[duration_column].replace(0, float("nan"))).mean()
    if outcome_column:
        totals["Average outcome"] = df[outcome_column].mean()
    return totals


def spending_by_group(df, group_column, cost_column, outcome_column):
    aggregates = {"Total spending": (cost_column, "sum"), "Average spending": (cost_column, "mean"), "Records": (cost_column, "count")}
    if outcome_column:
        aggregates["Average outcome"] = (outcome_column, "mean")
    summary = df.groupby(group_column).agg(**aggregates).reset_index()
    if outcome_column:
        summary["Spending per outcome point"] = summary["Average spending"] / summary["Average outcome"].replace(0, float("nan"))
    return summary.sort_values("Total spending", ascending=False).round(3)


# ---------------------------------------------------------------------
# PART C : BEFORE vs AFTER (original data vs processed data)
# ---------------------------------------------------------------------

def compare_before_after(original_totals, processed_totals):
    rows = []
    for name in original_totals:
        if name in processed_totals:
            before, after = original_totals[name], processed_totals[name]
            rows.append({"Metric": name, "Before (original)": round(before, 3), "After (processed)": round(after, 3),
                         "Change": round(after - before, 3), "% change": percent_change(before, after)})
    return pd.DataFrame(rows)


def make_before_after_chart(comparison):
    figure = go.Figure()
    figure.add_trace(go.Bar(x=comparison["Metric"], y=comparison["Before (original)"], name="Before"))
    figure.add_trace(go.Bar(x=comparison["Metric"], y=comparison["After (processed)"], name="After"))
    figure.update_layout(barmode="group", title="Financial metrics: original vs processed")
    return figure


def pick_column(label, options, default_options, key):
    """Selectbox that starts with the automatically detected column."""
    choices = [None] + options
    index = choices.index(default_options[0]) if default_options and default_options[0] in choices else 0
    return st.selectbox(label, choices, index=index, key=key)


def first_match(df, words):
    for column in get_column_groups(df)["numeric"]:
        if any(word in column.lower() for word in words):
            return [column]
    return []


# ---------------------------------------------------------------------
# PART D : THE PAGE
# ---------------------------------------------------------------------

def show_page():
    st.title("💼 Business, Profit & Loss Analysis")
    need_data()
    original, working = get_original(), get_working()
    groups = get_column_groups(working)
    detected = find_business_columns(working)
    numeric = groups["numeric"]
    categorical = [c for c in groups["categorical"] if working[c].nunique() <= 60]
    time_columns = groups["time"]

    st.subheader("1. Financial columns")
    st.write("Detected automatically from column names. You can change them if the detection is wrong.")
    c1, c2, c3 = st.columns(3)
    with c1:
        revenue = pick_column("Revenue / sales column", numeric, detected["revenue"], "rev")
    with c2:
        expense = pick_column("Expense / cost / budget column", numeric, detected["expense"], "exp")
    with c3:
        profit = pick_column("Existing profit column (optional)", numeric, detected["profit"], "pro")

    can_do_pl = (revenue is not None and expense is not None) or profit is not None

    if can_do_pl:
        show_profit_loss(original, working, revenue, expense, profit, categorical, time_columns)
    elif expense is not None:
        st.warning("⚠️ **Profit & loss cannot be calculated:** this dataset has a cost/budget column (**" + expense
                   + "**) but no revenue or profit column. Profit and loss are not estimated or invented. "
                   "Below is a real **budget / spending analysis** of the data that does exist.")
        show_budget_analysis(original, working, expense, categorical, time_columns, numeric)
    else:
        st.error("No revenue, expense, cost, budget or profit column was found, so business analysis cannot be performed. "
                 "If your dataset has such a column under a different name, select it above.")


def show_profit_loss(original, working, revenue, expense, profit, categorical, time_columns):
    st.subheader("2. Profit & loss summary (working copy)")
    totals = run_operation("Calculate profit and loss", calculate_pl_totals, "pandas → column arithmetic, `sum()`",
                           "Profit = revenue − expense for each row, then add everything up.", working[[c for c in [revenue, expense, profit] if c]],
                           (working, revenue, expense, profit),
                           [("result[revenue] - result[expense]", "profit of each record; negative means a loss")])
    cards = [(name, f"{value:,.2f}" if isinstance(value, float) else f"{value:,}", None) for name, value in list(totals.items())[:6]]
    kpi_cards(cards[:4])
    kpi_cards(cards[4:])
    net = totals["Net profit"]
    st.info("Overall the data shows a **" + ("net profit" if net > 0 else "net loss" if net < 0 else "break-even") + "** of " + f"{net:,.2f}"
            + ". " + str(totals["Losing rows"]) + " record(s) made a loss and " + str(totals["Profitable rows"]) + " made a profit.")

    data = add_profit_columns(working, revenue, expense, profit)
    if revenue and expense:
        figure = go.Figure()
        figure.add_trace(go.Bar(x=["Revenue", "Expenses", "Net profit"], y=[totals["Total revenue"], totals["Total expenses"], net]))
        figure.update_layout(title="Revenue vs expenses vs profit")
        show_chart(figure)
    show_chart(px.pie(data["Result"].value_counts().reset_index(), names="Result", values="count", title="Profit vs loss records"))

    if categorical:
        st.subheader("3. Category-wise profitability")
        category = st.selectbox("Category", categorical, key="pl_cat")
        show_code("Profit by category", profit_by_category, "pandas → `groupby().sum()`", "Add up revenue, expense and profit per category.")
        table = profit_by_category(working, category, revenue, expense, profit)
        st.dataframe(table)
        show_chart(px.bar(table.head(20), x=category, y="Profit (calculated)", title="Profit by " + category))

    if time_columns:
        st.subheader("4. Performance over time")
        time_column = st.selectbox("Time column", time_columns, key="pl_time")
        period = st.radio("Period", ["Year", "Month"], horizontal=True) if pd.api.types.is_datetime64_any_dtype(working[time_column]) else "Year"
        show_code("Profit by time", profit_by_time, "pandas → `dt.to_period()`, `groupby()`", "Total per month or year.")
        table = profit_by_time(working, time_column, revenue, expense, profit, period)
        show_chart(px.line(table, x="Period", y=[c for c in table.columns if c != "Period"], markers=True, title="Financial performance over time"))
        st.dataframe(table)

    st.subheader("5. Before vs after (original vs processed data)")
    try:
        before = calculate_pl_totals(original, revenue, expense, profit)
        after = calculate_pl_totals(working, revenue, expense, profit)
    except KeyError:
        st.warning("A selected financial column no longer exists in one of the datasets, so the comparison is not possible.")
        return
    comparison = compare_before_after(before, after)
    st.dataframe(comparison)
    show_chart(make_before_after_chart(comparison[comparison["Metric"].isin(["Total revenue", "Total expenses", "Net profit"])]))
    if comparison["Change"].abs().sum() == 0:
        st.success("Preprocessing did not change any financial value (no values were artificially modified).")
    else:
        st.info("Differences come only from rows/values removed or capped during preprocessing. No improvement is assumed.")


def show_budget_analysis(original, working, cost_column, categorical, time_columns, numeric):
    duration_default = first_match(working, ["duration", "days", "hours", "months"])
    outcome_default = first_match(working, ["success", "score", "rate", "rating"])
    c1, c2 = st.columns(2)
    with c1:
        duration = pick_column("Duration column (optional)", [c for c in numeric if c != cost_column], duration_default, "dur")
    with c2:
        outcome = pick_column("Outcome / success column (optional)", [c for c in numeric if c != cost_column], outcome_default, "out")

    st.subheader("2. Spending summary")
    totals = run_operation("Calculate spending totals", budget_totals, "pandas → `sum()`, `mean()`, `median()`, `max()`",
                           "Total and average of the cost column.", working[[cost_column]], (working, cost_column, duration, outcome))
    items = list(totals.items())
    kpi_cards([(n, f"{v:,.2f}", None) for n, v in items[:3]])
    kpi_cards([(n, f"{v:,.2f}", None) for n, v in items[3:6]])
    show_chart(px.histogram(working, x=cost_column, nbins=30, marginal="box", title="Distribution of " + cost_column))

    if categorical:
        st.subheader("3. Spending by category")
        group = st.selectbox("Group by", categorical, key="bud_group")
        show_code("Spending by group", spending_by_group, "pandas → `groupby().agg()`", "Total, average and count of spending per group.",
                  [("df.groupby(group_column).agg(...)", "calculates several summaries per group at once")])
        table = spending_by_group(working, group, cost_column, outcome)
        st.dataframe(table)
        show_chart(px.bar(table.head(20), x=group, y="Total spending", title="Total spending by " + group))
        top = table.iloc[0]
        st.info("**" + str(top[group]) + "** has the highest total spending (" + f"{top['Total spending']:,.2f}" + ").")
        if outcome:
            best = table.sort_values("Spending per outcome point").iloc[0]
            st.info("Lowest spending per outcome point: **" + str(best[group]) + "** (" + str(best["Spending per outcome point"]) + ").")
            show_chart(px.scatter(table, x="Average spending", y="Average outcome", size="Records", hover_name=group, title="Is higher spending linked to a better outcome?"))

    if time_columns:
        st.subheader("4. Spending over time")
        time_column = st.selectbox("Time column", time_columns, key="bud_time")
        yearly = working.groupby(time_column)[cost_column].agg(["sum", "mean"]).reset_index()
        show_chart(px.line(yearly, x=time_column, y=["sum", "mean"], markers=True, title="Total and average spending over time"))
        st.dataframe(yearly)

    st.subheader("5. Before vs after (original vs processed data)")
    try:
        before = budget_totals(original, cost_column, duration, outcome)
        after = budget_totals(working, cost_column, duration, outcome)
    except KeyError:
        st.warning("A selected column no longer exists in the original or processed data, so the comparison is not possible.")
        return
    comparison = compare_before_after(before, after)
    st.dataframe(comparison)
    show_chart(make_before_after_chart(comparison[comparison["Metric"].isin(["Total spending", "Average per record", "Median per record"])]))
    if comparison["Change"].abs().sum() == 0:
        st.success("Preprocessing did not change any spending value.")
    else:
        st.info("Differences come only from rows removed or values capped during preprocessing.")
