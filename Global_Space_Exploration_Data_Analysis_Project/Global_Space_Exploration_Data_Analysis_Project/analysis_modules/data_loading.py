# =====================================================================
# FILE 1 : data_loading.py
# PURPOSE: Upload a dataset, understand its structure, and provide the
#          small helper functions that every other file reuses
#          (code display, KPI cards, dataset chooser, column groups).
# =====================================================================

import io
import re
import inspect
import zipfile
import warnings

import numpy as np
import pandas as pd
import streamlit as st

# File types the uploader accepts
SUPPORTED_TYPES = ["csv", "tsv", "txt", "xlsx", "xlsm", "xls", "ods", "json", "zip"]


# ---------------------------------------------------------------------
# PART A : SMALL HELPERS USED BY ALL FILES
# ---------------------------------------------------------------------

def show_code(title, function, library, purpose, line_notes=None):
    """Show the REAL source code of a function that is executed in the app."""
    with st.expander("🧑‍💻 Python code: " + title):
        st.markdown("**Library / function used:** " + library)
        st.markdown("**Purpose:** " + purpose)
        st.code(inspect.getsource(function), language="python")
        if line_notes:
            st.markdown("**Important lines explained**")
            for code_text, meaning in line_notes:
                st.markdown("- `" + code_text + "` → " + meaning)


def show_result(result):
    """Display any simple result (table, series, text, number...) nicely."""
    if isinstance(result, pd.DataFrame):
        st.dataframe(result)
    elif isinstance(result, pd.Series):
        st.dataframe(result.to_frame(name="value"))
    elif isinstance(result, dict):
        st.dataframe(pd.DataFrame({"item": list(result.keys()), "value": [str(v) for v in result.values()]}))
    else:
        st.write(result)


def run_operation(name, function, library, purpose, input_df, args=(), line_notes=None):
    """One complete 'operation block': code -> input -> execution -> output."""
    st.markdown("#### ▶ " + name)
    show_code(name, function, library, purpose, line_notes)
    st.markdown("**Input data before execution** (first 5 real records)")
    st.dataframe(input_df.head(5))
    result = function(*args)
    st.markdown("**Output after execution**")
    show_result(result)
    return result


def show_chart(figure):
    """Show a plotly chart with a unique key (avoids duplicate-element errors)."""
    st.session_state["chart_counter"] = st.session_state.get("chart_counter", 0) + 1
    st.plotly_chart(figure, key="chart_" + str(st.session_state["chart_counter"]))


def kpi_cards(items):
    """items = list of (label, value, delta_text or None)."""
    columns = st.columns(len(items))
    for column, (label, value, delta) in zip(columns, items):
        column.metric(label, value, delta)


def percent_change(before, after):
    """Percentage change from before to after (returns text)."""
    if before == 0 and after == 0:
        return "0.0%"
    if before == 0:
        return "n/a (was 0)"
    return str(round((after - before) / abs(before) * 100, 2)) + "%"


def is_text_column(series):
    """True when a column holds text."""
    return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series) \
        or isinstance(series.dtype, pd.CategoricalDtype)


def get_original():
    return st.session_state.get("original_df")


def get_working():
    return st.session_state.get("working_df")


def need_data():
    """Stop a page politely when no dataset has been uploaded yet."""
    if get_original() is None:
        st.warning("📂 Please upload a dataset first (go to **Upload & Understand**).")
        st.stop()


def choose_dataset(label="Dataset to analyse"):
    """Let the user pick the original or the processed dataset."""
    options = ["Processed (working copy)", "Original (untouched)"]
    choice = st.radio(label, options, horizontal=True, key="choice_" + label)
    if choice.startswith("Original"):
        return get_original()
    return get_working()


# ---------------------------------------------------------------------
# PART B : LOADING FILES
# ---------------------------------------------------------------------

def read_table_from_bytes(file_name, file_bytes, sheet_name=0):
    """Read csv / tsv / txt / excel / json / zip bytes into a DataFrame."""
    extension = file_name.lower().split(".")[-1]
    file_object = io.BytesIO(file_bytes)

    if extension == "csv":
        try:
            table = pd.read_csv(file_object)
        except UnicodeDecodeError:
            file_object.seek(0)
            table = pd.read_csv(file_object, encoding="latin-1")
    elif extension == "tsv":
        table = pd.read_csv(file_object, sep="\t")
    elif extension == "txt":
        table = pd.read_csv(file_object, sep=None, engine="python")   # guesses the separator
    elif extension in ["xlsx", "xlsm", "xls"]:
        table = pd.read_excel(file_object, sheet_name=sheet_name)
    elif extension == "ods":
        table = pd.read_excel(file_object, sheet_name=sheet_name, engine="odf")
    elif extension == "json":
        try:
            table = pd.read_json(file_object)
        except ValueError:
            table = pd.json_normalize(pd.read_json(io.BytesIO(file_bytes), typ="series").tolist())
    elif extension == "zip":
        archive = zipfile.ZipFile(file_object)
        for inner_name in archive.namelist():
            inner_extension = inner_name.lower().split(".")[-1]
            if inner_extension in SUPPORTED_TYPES and inner_extension != "zip" and not inner_name.startswith("__MACOSX"):
                return read_table_from_bytes(inner_name, archive.read(inner_name))
        raise ValueError("The ZIP file does not contain a supported table file.")
    else:
        raise ValueError("Unsupported file type: ." + extension)
    return table


def load_dataset(file_name, file_bytes, sheet_name=0):
    """Load the file, then do basic safety checks."""
    table = read_table_from_bytes(file_name, file_bytes, sheet_name)
    if table.shape[0] == 0 or table.shape[1] == 0:
        raise ValueError("The file was read, but it contains no rows or no columns.")
    table.columns = [str(name).strip() for name in table.columns]   # clean column names
    return table


# ---------------------------------------------------------------------
# PART C : UNDERSTANDING THE DATA
# ---------------------------------------------------------------------

def detect_column_kind(series, column_name):
    """Decide what a column really contains."""
    values = series.dropna()
    name = column_name.lower()
    if pd.api.types.is_bool_dtype(series):
        return "categorical"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_numeric_dtype(series):
        if "year" in name and len(values) > 0 and values.between(1800, 2100).all():
            return "year"
        return "numeric"
    if len(values) == 0:
        return "categorical"

    sample = values.astype(str).head(500)
    # numbers stored as text, e.g. "$1,200"
    cleaned = sample.str.replace(r"[\$€£%,\s]", "", regex=True)
    if pd.to_numeric(cleaned, errors="coerce").notna().mean() >= 0.9:
        return "numeric_text"
    # dates stored as text
    looks_like_date = sample.str.match(r"^\d{1,4}[-/\.]\d{1,2}[-/\.]\d{1,4}").mean() >= 0.8
    if looks_like_date or any(word in name for word in ["date", "time", "month"]):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(sample, errors="coerce")
        if parsed.notna().mean() >= 0.9:
            return "datetime_text"

    unique_count = values.nunique()
    unique_ratio = unique_count / len(values)
    if unique_count > 50 and unique_ratio > 0.9:
        return "identifier_text"
    if sample.str.contains(",").mean() >= 0.5 and unique_count > 20:
        return "list_text"
    if unique_count > 50:
        return "categorical_high"
    return "categorical"


def profile_columns(df):
    """One row per column: type, kind, missing, unique, example value."""
    rows = []
    for column in df.columns:
        series = df[column]
        example = series.dropna().iloc[0] if series.notna().any() else None
        rows.append({
            "Column": column,
            "Python dtype": str(series.dtype),
            "Detected kind": detect_column_kind(series, column),
            "Missing": int(series.isna().sum()),
            "Unique values": int(series.nunique()),
            "Example": str(example),
        })
    return pd.DataFrame(rows)


def get_column_groups(df):
    """Group column names by kind so every page can pick suitable columns."""
    groups = {"numeric": [], "year": [], "datetime": [], "categorical": [],
              "identifier": [], "list_text": [], "numeric_text": [], "datetime_text": []}
    for column in df.columns:
        kind = detect_column_kind(df[column], column)
        if kind in ["categorical", "categorical_high"]:
            groups["categorical"].append(column)
        elif kind == "identifier_text":
            groups["identifier"].append(column)
        else:
            groups[kind].append(column)
    groups["numeric_all"] = groups["numeric"] + groups["year"]       # numbers incl. year
    groups["time"] = groups["datetime"] + groups["year"]            # columns usable for trends
    return groups


def find_business_columns(df):
    """Look for money related numeric columns using words in the column names."""
    words = {
        "revenue": ["revenue", "sales", "income", "turnover"],
        "expense": ["expense", "cost", "spend", "budget"],
        "profit": ["profit", "earning", "net_income"],
    }
    found = {"revenue": [], "expense": [], "profit": []}
    for column in df.columns:
        if not pd.api.types.is_numeric_dtype(df[column]):
            continue
        for role, keyword_list in words.items():
            if any(word in column.lower() for word in keyword_list):
                found[role].append(column)
    return found


def decide_analyses(df):
    """Decide which analyses are possible for this dataset and why."""
    groups = get_column_groups(df)
    business = find_business_columns(df)
    rows_count = len(df)
    checks = [
        ("Data cleaning & preprocessing", True, "Works on any table."),
        ("Descriptive statistics", len(groups["numeric_all"]) > 0, str(len(groups["numeric_all"])) + " numeric column(s) found."),
        ("Correlation analysis", len(groups["numeric_all"]) >= 2, "Needs at least 2 numeric columns."),
        ("Categorical analysis", len(groups["categorical"]) > 0, str(len(groups["categorical"])) + " categorical column(s) found."),
        ("Trend analysis", len(groups["time"]) > 0 and len(groups["numeric"]) > 0, "Needs a date/year column and a numeric column."),
        ("Profit & loss analysis", len(business["revenue"]) > 0 and len(business["expense"]) + len(business["profit"]) > 0,
         "Needs revenue AND expense/cost (or profit) columns. Found revenue: " + str(business["revenue"])
         + ", expense/cost: " + str(business["expense"]) + ", profit: " + str(business["profit"])),
        ("Budget / cost analysis", len(business["expense"]) > 0, "Cost-like columns: " + str(business["expense"])),
        ("Prediction (machine learning)", rows_count >= 30 and df.shape[1] >= 2, "Needs at least 30 rows and 2 columns (found " + str(rows_count) + " rows)."),
        ("Forecasting", len(groups["time"]) > 0 and len(groups["numeric"]) > 0, "Needs a time column and a numeric column."),
    ]
    return pd.DataFrame([{"Analysis": a, "Possible?": "✅ Yes" if ok else "❌ No", "Reason": r} for a, ok, r in checks])


# Small functions that are displayed as code and executed in the page
def get_shape(df):
    return {"rows": df.shape[0], "columns": df.shape[1]}


def get_first_rows(df, how_many):
    return df.head(how_many)


def get_column_names(df):
    return pd.DataFrame({"Column name": df.columns.tolist()})


def get_data_types(df):
    return df.dtypes.astype(str)


def get_missing_values(df):
    return df.isnull().sum()


def get_duplicate_count(df):
    return df.duplicated().sum()


def get_unique_counts(df):
    return df.nunique()


# ---------------------------------------------------------------------
# PART D : THE PAGE
# ---------------------------------------------------------------------

def show_page():
    st.title("📂 Upload & Understand Your Dataset")
    st.write("Upload any table (CSV, TSV, TXT, Excel, ODS, JSON or a ZIP containing one). "
             "The app inspects it immediately. Your original upload is **never modified**.")

    uploaded = st.file_uploader("Choose a dataset file", type=SUPPORTED_TYPES)

    if uploaded is not None:
        file_bytes = uploaded.getvalue()
        file_id = uploaded.name + "_" + str(len(file_bytes))
        sheet_name = 0
        extension = uploaded.name.lower().split(".")[-1]
        if extension in ["xlsx", "xlsm", "xls"]:
            try:
                sheets = pd.ExcelFile(io.BytesIO(file_bytes)).sheet_names
                if len(sheets) > 1:
                    sheet_name = st.selectbox("This workbook has several sheets. Choose one:", sheets)
                file_id = file_id + "_" + str(sheet_name)
            except Exception as error:
                st.error("Could not open the Excel file: " + str(error))
                st.stop()

        if st.session_state.get("file_id") != file_id:       # a new file was uploaded
            try:
                table = load_dataset(uploaded.name, file_bytes, sheet_name)
            except Exception as error:
                st.error("❌ Could not load this file. " + str(error))
                st.stop()
            for old_key in ["pipeline_log", "pipeline_options", "model_result"]:
                st.session_state.pop(old_key, None)
            st.session_state["file_id"] = file_id
            st.session_state["file_name"] = uploaded.name
            st.session_state["original_df"] = table            # never changed later
            st.session_state["working_df"] = table.copy()      # separate working copy
            st.success("✅ Loaded **" + uploaded.name + "** successfully.")

    df = get_original()
    if df is None:
        st.info("👆 Upload a file to begin. Every table, chart, number and prediction in this app is built from your file.")
        return

    if len(df) < 10:
        st.warning("⚠️ Only " + str(len(df)) + " rows found. Statistics and predictions will be limited.")

    profile = profile_columns(df)
    groups = get_column_groups(df)

    # ---- Overview ----
    st.header("1️⃣ Dataset overview")
    st.caption("File: " + str(st.session_state.get("file_name")))
    kpi_cards([
        ("Records (rows)", f"{df.shape[0]:,}", None),
        ("Columns", df.shape[1], None),
        ("Numeric columns", len(groups["numeric_all"]), None),
        ("Categorical columns", len(groups["categorical"]), None),
        ("Missing cells", f"{int(df.isna().sum().sum()):,}", None),
        ("Duplicate rows", int(df.duplicated().sum()), None),
    ])
    st.subheader("Searchable data table")
    st.caption("Use the search icon on the table (top-right) or click column headers to sort.")
    st.dataframe(df)

    st.subheader("Automatic column understanding")
    st.dataframe(profile)
    kinds_text = []
    for name, columns in groups.items():
        if name in ["numeric_all", "time"] or len(columns) == 0:
            continue
        kinds_text.append("**" + name + "**: " + ", ".join(columns))
    st.markdown("  \n".join(kinds_text))

    st.subheader("Which analyses are possible for this dataset?")
    st.dataframe(decide_analyses(df))

    # ---- Step by step understanding with code ----
    st.header("2️⃣ Step-by-step data inspection (with Python code)")

    st.markdown("#### ▶ Loading the dataset")
    show_code("Load the uploaded file", load_dataset, "pandas → `pd.read_csv()`, `pd.read_excel()`, `pd.read_json()`",
              "Turn the uploaded file bytes into a pandas DataFrame and check it is not empty.",
              [("pd.read_csv(file_object)", "reads a CSV file into a table"),
               ("table.columns = [...]", "removes accidental spaces from column names")])
    st.write("Input: file **" + str(st.session_state.get("file_name")) + "** → Output: a table with **"
             + str(df.shape[0]) + " rows** and **" + str(df.shape[1]) + " columns**.")

    st.markdown("#### ▶ Preview records")
    show_code("Look at the first rows", get_first_rows, "pandas → `df.head(n)`", "See the first n records.",
              [("df.head(5)", "returns the first 5 rows")])
    rows_to_show = st.slider("Rows to preview", 3, min(50, len(df)) if len(df) > 3 else 3, min(5, len(df)))
    st.dataframe(df.head(rows_to_show))
    st.info("Each row is one record. Compare these values with the column types detected above.")

    r1 = run_operation("Shape of the data", get_shape, "pandas → `df.shape`", "Count rows and columns.", df, (df,),
                       [("df.shape", "a pair (rows, columns)")])
    st.info("The dataset has " + str(r1["rows"]) + " records and " + str(r1["columns"]) + " columns.")

    run_operation("Column names", get_column_names, "pandas → `df.columns`", "List every column.", df, (df,))

    run_operation("Data types", get_data_types, "pandas → `df.dtypes`", "See how pandas stores each column.", df, (df,),
                  [("df.dtypes", "int64/float64 = numbers, str/object = text, datetime64 = dates")])
    st.info("Columns stored as text but holding numbers or dates are flagged in the table above and fixed in Preprocessing.")

    missing = run_operation("Missing values", get_missing_values, "pandas → `df.isnull().sum()`",
                            "Count empty cells in each column.", df, (df,),
                            [("df.isnull()", "True where a cell is empty"), (".sum()", "adds the True values per column")])
    st.info("Total missing cells: **" + str(int(missing.sum())) + "**. "
            + ("No cleaning is needed for missing data." if missing.sum() == 0 else "These will be handled in Preprocessing."))

    duplicates = run_operation("Duplicate rows", get_duplicate_count, "pandas → `df.duplicated().sum()`",
                               "Count rows that are exact copies of an earlier row.", df, (df,))
    st.info("Duplicate rows found: **" + str(int(duplicates)) + "**.")

    run_operation("Unique values per column", get_unique_counts, "pandas → `df.nunique()`",
                  "Count distinct values (tells categorical from identifier columns).", df, (df,))

    run_operation("Column kind detection", profile_columns, "pandas + `pd.to_numeric`, `pd.to_datetime`",
                  "Automatically decide whether each column is numeric, categorical, date, identifier...", df, (df,),
                  [("pd.to_numeric(..., errors='coerce')", "tests whether text can be turned into numbers"),
                   ("series.nunique()", "counts distinct values to spot identifier columns")])

    business = find_business_columns(df)
    run_operation("Business / financial column detection", find_business_columns, "Python string search on column names",
                  "Find revenue, expense/cost and profit columns by their names.", df, (df,))
    st.info("Revenue columns: " + str(business["revenue"]) + " | Expense/cost columns: " + str(business["expense"])
            + " | Profit columns: " + str(business["profit"]))
