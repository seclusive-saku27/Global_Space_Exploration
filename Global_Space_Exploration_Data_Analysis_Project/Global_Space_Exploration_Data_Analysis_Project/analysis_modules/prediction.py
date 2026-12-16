# =====================================================================
# FILE 5 : prediction.py
# PURPOSE: Beginner-friendly machine learning (regression and
#          classification), feature selection, evaluation charts,
#          custom predictions and simple time-based forecasting.
# =====================================================================

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from analysis_modules.data_loading import (
    get_column_groups, show_code, show_chart, kpi_cards, need_data, choose_dataset,
    is_text_column, run_operation,
)


# ---------------------------------------------------------------------
# PART A : PREPARING DATA FOR MACHINE LEARNING
# ---------------------------------------------------------------------

def detect_problem_type(target_series):
    """Numbers with many different values -> regression. Otherwise classification."""
    if pd.api.types.is_numeric_dtype(target_series) and target_series.nunique() > 15:
        return "Regression"
    return "Classification"


def prepare_feature_table(df, feature_columns):
    """Keep chosen columns, turn dates into numbers and fill empty cells."""
    table = df[feature_columns].copy()
    for column in feature_columns:
        if pd.api.types.is_datetime64_any_dtype(table[column]):
            table[column + "_year"] = table[column].dt.year
            table[column + "_month"] = table[column].dt.month
            table = table.drop(columns=[column])
    for column in table.columns:
        if pd.api.types.is_numeric_dtype(table[column]):
            table[column] = table[column].fillna(table[column].median())
        else:
            mode = table[column].mode()
            table[column] = table[column].fillna(mode.iloc[0] if len(mode) else "Unknown").astype(str)
    return table


def encode_features(table, training_columns=None):
    """Turn text columns into 0/1 columns (one-hot encoding)."""
    encoded = pd.get_dummies(table, dtype=float)
    if training_columns is not None:
        encoded = encoded.reindex(columns=training_columns, fill_value=0.0)
    return encoded


def rank_features(x_encoded, y, problem_type):
    """Score every feature: how strongly does it relate to the target?"""
    score_function = f_regression if problem_type == "Regression" else f_classif
    selector = SelectKBest(score_function, k="all")
    selector.fit(x_encoded, y)
    ranking = pd.DataFrame({"Feature": x_encoded.columns, "Score": np.nan_to_num(selector.scores_)})
    return ranking.sort_values("Score", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------
# PART B : TRAINING AND EVALUATION
# ---------------------------------------------------------------------

def build_model(name):
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree (regression)": DecisionTreeRegressor(max_depth=6, random_state=42),
        "Random Forest (regression)": RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=1),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree (classification)": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Random Forest (classification)": RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, n_jobs=1),
        "K-Nearest Neighbours": KNeighborsClassifier(n_neighbors=5),
    }
    return models[name]


def train_and_test(x_encoded, y, model_name, test_size):
    """Split the data, scale it, train the model and predict on unseen rows."""
    x_train, x_test, y_train, y_test = train_test_split(x_encoded, y, test_size=test_size, random_state=42)
    scaler = StandardScaler().fit(x_train)                  # learn scaling from training rows only
    x_train_scaled, x_test_scaled = scaler.transform(x_train), scaler.transform(x_test)
    model = build_model(model_name)
    model.fit(x_train_scaled, y_train)                      # the model learns here
    predictions = model.predict(x_test_scaled)              # predictions for unseen rows
    return model, scaler, x_train, x_test, y_train, y_test, predictions


def regression_scores(y_true, y_predicted):
    mse = mean_squared_error(y_true, y_predicted)
    return {"MAE": mean_absolute_error(y_true, y_predicted), "MSE": mse, "RMSE": float(np.sqrt(mse)), "R-squared": r2_score(y_true, y_predicted)}


def classification_scores(y_true, y_predicted):
    return {"Accuracy": accuracy_score(y_true, y_predicted),
            "Precision": precision_score(y_true, y_predicted, average="weighted", zero_division=0),
            "Recall": recall_score(y_true, y_predicted, average="weighted", zero_division=0),
            "F1-score": f1_score(y_true, y_predicted, average="weighted", zero_division=0)}


def baseline_scores(x_train, x_test, y_train, y_test, problem_type):
    """A 'dummy' model that ignores the features. A useful model must beat it."""
    if problem_type == "Regression":
        dummy = DummyRegressor(strategy="mean").fit(x_train, y_train)
        return regression_scores(y_test, dummy.predict(x_test))
    dummy = DummyClassifier(strategy="most_frequent").fit(x_train, y_train)
    return classification_scores(y_test, dummy.predict(x_test))


def forecast_next_periods(yearly, time_column, value_column, periods_ahead):
    """Fit a straight line to the history and extend it into the future."""
    x = yearly[[time_column]].values
    y = yearly[value_column].values
    test_count = max(2, int(len(yearly) * 0.2))
    model = LinearRegression().fit(x[:-test_count], y[:-test_count])      # learn from older periods
    holdout_scores = regression_scores(y[-test_count:], model.predict(x[-test_count:]))   # test on the latest periods
    final_model = LinearRegression().fit(x, y)
    last = yearly[time_column].max()
    future_x = np.arange(last + 1, last + 1 + periods_ahead).reshape(-1, 1)
    future = pd.DataFrame({time_column: future_x.ravel(), value_column: final_model.predict(future_x)})
    return final_model, holdout_scores, future


# ---------------------------------------------------------------------
# PART C : PAGES
# ---------------------------------------------------------------------

def show_prediction_page():
    st.title("🤖 Prediction (Machine Learning)")
    need_data()
    df = choose_dataset("Prediction dataset")
    groups = get_column_groups(df)

    if len(df) < 30:
        st.error("At least 30 rows are needed to train and test a model. This dataset has " + str(len(df)) + ".")
        return
    if df.shape[1] < 2:
        st.error("At least 2 columns are needed (one target and one feature).")
        return

    st.subheader("1. Choose target and features")
    target = st.selectbox("Target column (what to predict)", df.columns.tolist())
    usable_features = [c for c in df.columns if c != target and c not in groups["identifier"] and c not in groups["list_text"]]
    skipped = [c for c in df.columns if c != target and c not in usable_features]
    features = st.multiselect("Input features", usable_features, default=usable_features)
    if skipped:
        st.caption("Skipped automatically (identifier or list-style text): " + ", ".join(skipped))
    if not features:
        st.warning("Select at least one feature.")
        return

    data = df[features + [target]].dropna(subset=[target])
    if len(data) < 30:
        st.error("Fewer than 30 rows have a value for the target.")
        return
    y = data[target]
    default_type = detect_problem_type(y)
    problem_type = st.radio("Problem type", ["Regression", "Classification"], index=0 if default_type == "Regression" else 1, horizontal=True)
    if problem_type == "Regression" and not pd.api.types.is_numeric_dtype(y):
        st.error("Regression needs a numeric target. Choose 'Classification' or another target.")
        return
    if problem_type == "Classification":
        if y.nunique() < 2:
            st.error("The target has only one class, so classification is impossible.")
            return
        if y.nunique() > 20:
            st.warning("The target has " + str(y.nunique()) + " classes. Accuracy will usually be low; consider regression or a simpler target.")
        y = y.astype(str)
    st.info("Detected problem type: **" + default_type + "** (target has " + str(data[target].nunique()) + " distinct values).")

    st.subheader("2. Prepare the features")
    feature_table = run_operation("Prepare and encode features", prepare_feature_table, "pandas → `fillna()`, `dt.year`",
                                  "Fill empty cells and convert dates to numbers.", data[features], (data, features))
    x_encoded = encode_features(feature_table)
    if x_encoded.shape[1] > 300:
        st.error("Too many encoded columns (" + str(x_encoded.shape[1]) + "). Remove high-cardinality text features.")
        return
    show_code("One-hot encoding", encode_features, "pandas → `pd.get_dummies()`", "Models need numbers, so every text category becomes its own 0/1 column.")
    st.write("Features after encoding: **" + str(x_encoded.shape[1]) + "** columns.")
    st.dataframe(x_encoded.head(5))

    st.subheader("3. Feature selection")
    ranking = run_operation("Rank features", rank_features, "scikit-learn → `SelectKBest`, `f_regression` / `f_classif`",
                            "Score how strongly each feature relates to the target.", x_encoded, (x_encoded, y, problem_type))
    show_chart(px.bar(ranking.head(15), x="Score", y="Feature", orientation="h", title="Top 15 features by relevance"))
    top_k = st.slider("Keep the top K features for the model", 1, x_encoded.shape[1], x_encoded.shape[1])
    x_selected = x_encoded[ranking["Feature"].head(top_k).tolist()]

    st.subheader("4. Split, train and test")
    c1, c2 = st.columns(2)
    model_choices = ["Linear Regression", "Decision Tree (regression)", "Random Forest (regression)"] if problem_type == "Regression" \
        else ["Logistic Regression", "Decision Tree (classification)", "Random Forest (classification)", "K-Nearest Neighbours"]
    model_name = c1.selectbox("Algorithm", model_choices)
    test_size = c2.slider("Test data share", 0.1, 0.5, 0.2, 0.05)
    show_code("Train and test the model", train_and_test, "scikit-learn → `train_test_split`, `StandardScaler`, `model.fit()`, `model.predict()`",
              "Split rows into training and testing parts, train on one part and predict the other.",
              [("train_test_split(..., test_size=0.2)", "keeps 20% of rows hidden for testing"),
               ("model.fit(x_train, y_train)", "the learning step"),
               ("model.predict(x_test)", "predictions for rows the model has never seen")])
    if st.button("🏋️ Train model"):
        try:
            result = train_and_test(x_selected, y, model_name, test_size)
        except Exception as error:
            st.error("Training failed: " + str(error))
            return
        st.session_state["model_result"] = {"result": result, "problem_type": problem_type, "model_name": model_name,
                                            "columns": x_selected.columns.tolist(), "target": target, "features": features,
                                            "feature_table": feature_table, "all_columns": x_encoded.columns.tolist()}

    saved = st.session_state.get("model_result")
    if not saved or saved["target"] != target or saved["problem_type"] != problem_type or saved["columns"] != x_selected.columns.tolist():
        st.info("Press **Train model** to see results.")
        return
    show_model_results(saved)


def show_model_results(saved):
    model, scaler, x_train, x_test, y_train, y_test, predictions = saved["result"]
    problem_type = saved["problem_type"]
    st.subheader("5. Results")
    kpi_cards([("Training rows", f"{len(x_train):,}", None), ("Testing rows", f"{len(x_test):,}", None), ("Model", saved["model_name"], None)])

    if problem_type == "Regression":
        scores = regression_scores(y_test, predictions)
    else:
        scores = classification_scores(y_test, predictions)
    baseline = baseline_scores(x_train, x_test, y_train, y_test, problem_type)
    show_code("Evaluation metrics", regression_scores if problem_type == "Regression" else classification_scores, "scikit-learn → `sklearn.metrics`",
              "Compare predictions with the real answers of the test rows.")
    table = pd.DataFrame({"Metric": list(scores.keys()), "Model": [round(v, 4) for v in scores.values()],
                          "Baseline (ignores features)": [round(baseline[k], 4) for k in scores]})
    st.dataframe(table)

    if problem_type == "Regression":
        r2, base_r2 = scores["R-squared"], baseline["R-squared"]
        if r2 <= max(base_r2, 0.05):
            st.warning("R² is " + str(round(r2, 3)) + ": the model explains almost none of the variation in the target, no better than always guessing the average. "
                       "The chosen features may not be related to this target in this dataset.")
        else:
            st.success("R² is " + str(round(r2, 3)) + ": the model explains about " + str(round(r2 * 100, 1)) + "% of the variation in the target, better than the baseline.")
        comparison = pd.DataFrame({"Actual": y_test.values, "Predicted": np.round(predictions, 3)})
        comparison["Error"] = (comparison["Predicted"] - comparison["Actual"]).round(3)
        figure = px.scatter(comparison, x="Actual", y="Predicted", title="Actual vs predicted (test rows)")
        low, high = comparison["Actual"].min(), comparison["Actual"].max()
        figure.add_trace(go.Scatter(x=[low, high], y=[low, high], mode="lines", name="Perfect prediction"))
        show_chart(figure)
        show_chart(px.histogram(comparison, x="Error", nbins=30, title="Prediction errors"))
    else:
        accuracy, base_accuracy = scores["Accuracy"], baseline["Accuracy"]
        if accuracy <= base_accuracy + 0.02:
            st.warning("Accuracy " + str(round(accuracy * 100, 1)) + "% is not better than the baseline of always predicting the most common class (" + str(round(base_accuracy * 100, 1)) + "%).")
        else:
            st.success("Accuracy " + str(round(accuracy * 100, 1)) + "% beats the baseline of " + str(round(base_accuracy * 100, 1)) + "%.")
        comparison = pd.DataFrame({"Actual": y_test.values, "Predicted": predictions})
        comparison["Correct?"] = np.where(comparison["Actual"] == comparison["Predicted"], "✅", "❌")
        labels = sorted(set(y_test) | set(predictions))
        if len(labels) <= 15:
            matrix = pd.DataFrame(confusion_matrix(y_test, predictions, labels=labels), index=labels, columns=labels)
            show_chart(px.imshow(matrix, text_auto=True, labels=dict(x="Predicted", y="Actual"), title="Confusion matrix"))
        else:
            st.info("Confusion matrix is skipped because there are more than 15 classes.")
    st.markdown("**Actual vs predicted (first 15 test rows)**")
    st.dataframe(comparison.head(15))

    if hasattr(model, "feature_importances_"):
        importance = pd.DataFrame({"Feature": saved["columns"], "Importance": model.feature_importances_}).sort_values("Importance", ascending=False).head(15)
        show_chart(px.bar(importance, x="Importance", y="Feature", orientation="h", title="What the model relied on most"))
    elif hasattr(model, "coef_"):
        coefficients = np.abs(model.coef_).mean(axis=0) if model.coef_.ndim > 1 else np.abs(model.coef_)
        importance = pd.DataFrame({"Feature": saved["columns"], "Weight (absolute)": coefficients}).sort_values("Weight (absolute)", ascending=False).head(15)
        show_chart(px.bar(importance, x="Weight (absolute)", y="Feature", orientation="h", title="Largest model weights"))

    # ---- custom prediction ----
    st.subheader("6. Try your own prediction")
    feature_table = saved["feature_table"]
    show_code("Predict for new input", predict_one_row, "scikit-learn → `model.predict()`", "Encode the typed values exactly like the training data, scale them and predict.")
    inputs = {}
    columns = st.columns(3)
    for number, column in enumerate(feature_table.columns):
        with columns[number % 3]:
            if pd.api.types.is_numeric_dtype(feature_table[column]):
                inputs[column] = st.number_input(column, value=float(feature_table[column].median()), key="in_" + column)
            else:
                inputs[column] = st.selectbox(column, sorted(feature_table[column].unique().tolist()), key="in_" + column)
    if st.button("🔮 Predict"):
        answer = predict_one_row(model, scaler, inputs, saved["all_columns"], saved["columns"])
        st.success("Predicted **" + saved["target"] + "**: " + (str(round(float(answer), 3)) if problem_type == "Regression" else str(answer)))


def predict_one_row(model, scaler, inputs, all_columns, used_columns):
    new_row = pd.DataFrame([inputs])
    encoded = encode_features(new_row, all_columns)[used_columns]
    return model.predict(scaler.transform(encoded))[0]


def show_forecast_page():
    st.title("📈 Forecasting")
    need_data()
    df = choose_dataset("Forecast dataset")
    groups = get_column_groups(df)
    if not groups["time"] or not groups["numeric"]:
        st.warning("Forecasting needs a date or year column and a numeric column. This dataset does not have both.")
        return
    time_column = st.selectbox("Time column", groups["time"])
    value_column = st.selectbox("Value to forecast", groups["numeric"])
    how = st.selectbox("Summarise each period with", ["mean", "sum", "count"])
    periods = st.slider("Periods ahead", 1, 10, 5)

    data = df[[time_column, value_column]].dropna()
    if pd.api.types.is_datetime64_any_dtype(data[time_column]):
        data[time_column] = data[time_column].dt.year      # forecast per year
    yearly = data.groupby(time_column)[value_column].agg(how).reset_index()
    if len(yearly) < 6:
        st.error("Only " + str(len(yearly)) + " time periods found; at least 6 are needed to forecast.")
        return

    show_code("Forecast with a trend line", forecast_next_periods, "scikit-learn → `LinearRegression`",
              "Learn the trend from older periods, test on the newest periods, then extend the line forward.")
    model, scores, future = forecast_next_periods(yearly, time_column, value_column, periods)
    kpi_cards([(k, round(v, 3), None) for k, v in scores.items()])
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=yearly[time_column], y=yearly[value_column], mode="lines+markers", name="History"))
    figure.add_trace(go.Scatter(x=yearly[time_column], y=model.predict(yearly[[time_column]].values), mode="lines", name="Trend line"))
    figure.add_trace(go.Scatter(x=future[time_column], y=future[value_column], mode="lines+markers", name="Forecast", line=dict(dash="dash")))
    figure.update_layout(title=how.capitalize() + " of " + value_column + " by " + time_column + " with forecast")
    show_chart(figure)
    st.dataframe(future.round(3))
    slope = model.coef_[0]
    st.info("The fitted trend changes by **" + str(round(slope, 4)) + "** per period. Holdout R² = " + str(round(scores["R-squared"], 3))
            + (" → the trend line is a weak guide; treat the forecast with caution." if scores["R-squared"] < 0.3 else " → the trend fits reasonably well."))
