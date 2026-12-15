"""Streamlit dashboard for the California property-price regression project."""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from model_utils import (
    BASELINE_LIMITATIONS,
    CATEGORICAL_COLUMN,
    INTEGER_INPUT_COLUMNS,
    NUMERIC_INPUT_COLUMNS,
    SIMPLE_FEATURE,
    TARGET_COLUMN,
    ModelSuite,
    get_dataset_statistics,
    get_valid_input_ranges,
    load_dataset,
    predict_multiple,
    predict_simple,
    train_models,
)


st.set_page_config(
    page_title="Property Price Prediction",
    page_icon="🏠",
    layout="wide",
)

PAGE_OVERVIEW = "Overview"
PAGE_PREDICTION = "Property Price Prediction"
PAGE_PERFORMANCE = "Model Performance"
PAGE_ANALYSIS = "Dataset Analysis"
PAGE_ABOUT = "About Project"
PAGES = (
    PAGE_OVERVIEW,
    PAGE_PREDICTION,
    PAGE_PERFORMANCE,
    PAGE_ANALYSIS,
    PAGE_ABOUT,
)

FEATURE_DESCRIPTIONS = {
    "longitude": "Geographic longitude of the census block (degrees).",
    "latitude": "Geographic latitude of the census block (degrees).",
    "housing_median_age": "Median age of homes in the census block (years).",
    "total_rooms": "Total rooms across households in the census block.",
    "total_bedrooms": "Total bedrooms across households in the census block.",
    "population": "Population of the census block (people).",
    "households": "Number of households in the census block.",
    "median_income": (
        "Median household income, recorded in tens of thousands of US dollars."
    ),
}

COLUMN_DESCRIPTIONS = {
    "longitude": "Census-block longitude, in geographic degrees.",
    "latitude": "Census-block latitude, in geographic degrees.",
    "housing_median_age": "Median age of homes in the census block, in years.",
    "total_rooms": "Total number of rooms across households in the block.",
    "total_bedrooms": "Total number of bedrooms across households in the block.",
    "population": "Population of the census block, in people.",
    "households": "Number of households in the census block.",
    "median_income": "Median household income in tens of thousands of USD.",
    "median_house_value": "Median house value for the census block, in USD; prediction target.",
    "ocean_proximity": "Census-block category describing proximity to the ocean.",
}


@st.cache_data(show_spinner=False)
def get_cached_dataset() -> pd.DataFrame:
    """Load the project dataset once and reuse it across Streamlit reruns."""
    return load_dataset()


@st.cache_resource(show_spinner="Training the baseline models...")
def get_cached_models() -> ModelSuite:
    """Train and retain the two notebook-baseline models for this app process."""
    return train_models(get_cached_dataset())


@st.cache_data(show_spinner=False)
def get_cached_statistics() -> dict[str, object]:
    return get_dataset_statistics(get_cached_dataset())


@st.cache_data(show_spinner=False)
def get_cached_input_ranges() -> dict[str, tuple[float, float]]:
    return get_valid_input_ranges(get_cached_dataset())


def _navigate_to_prediction() -> None:
    st.session_state["selected_page"] = PAGE_PREDICTION


def _metric_card(label: str, value: str, help_text: str | None = None) -> None:
    with st.container(border=True):
        st.metric(label=label, value=value, help=help_text)


def _page_overview(
    dataset: pd.DataFrame,
    statistics: dict[str, object],
    models: ModelSuite,
) -> None:
    st.title("Property Price Prediction")
    st.write(
        "Explore historical California housing data and compare two linear "
        "regression baselines. The dashboard brings the project dataset, "
        "model results, and prediction inputs together in one place."
    )

    metrics_by_model = {
        "Simple Linear Regression": models.simple_metrics,
        "Multiple Linear Regression": models.multiple_metrics,
    }
    best_model = max(
        metrics_by_model,
        key=lambda name: metrics_by_model[name]["R2 Score"],
    )
    best_r2 = metrics_by_model[best_model]["R2 Score"]
    missing_values = int(dataset.isna().sum().sum())
    row_count, column_count = dataset.shape

    cards = st.columns(4)
    with cards[0]:
        _metric_card("Dataset records", f"{row_count:,}")
    with cards[1]:
        _metric_card("Dataset columns", f"{column_count}")
    with cards[2]:
        _metric_card("Missing values", f"{missing_values:,}")
    with cards[3]:
        _metric_card("Regression models", str(len(metrics_by_model)))

    st.subheader("Best baseline")
    st.success(
        f"**{best_model}** currently has the highest test-set R² "
        f"({best_r2:.4f}). R² is a regression measure, not prediction accuracy."
    )

    st.subheader("Project workflow")
    workflow = st.columns(4)
    workflow_items = (
        ("1. Explore", "Review the data, missing values, and feature distributions."),
        ("2. Prepare", "Use the notebook's median imputation and category encoding."),
        ("3. Compare", "Evaluate both models on the original 80/20 split."),
        ("4. Predict", "Enter district-level features for an estimated value."),
    )
    for column, (heading, detail) in zip(workflow, workflow_items):
        with column:
            with st.container(border=True):
                st.markdown(f"**{heading}**")
                st.caption(detail)

    st.caption(
        f"Dataset summary covers {statistics['row_count']:,} records and "
        f"{statistics['column_count']} required columns."
    )
    st.button(
        "Open property price prediction",
        type="primary",
        on_click=_navigate_to_prediction,
        width="stretch",
    )


def _number_input(
    column: str,
    ranges: dict[str, tuple[float, float]],
    defaults: dict[str, float],
    key_prefix: str,
) -> int | float:
    minimum, maximum = ranges[column]
    description = FEATURE_DESCRIPTIONS[column]
    default = defaults[column]

    if column in INTEGER_INPUT_COLUMNS:
        min_value = math.ceil(minimum)
        max_value = math.floor(maximum)
        value = min(max(round(default), min_value), max_value)
        result = st.number_input(
            column.replace("_", " ").title(),
            min_value=min_value,
            max_value=max_value,
            value=value,
            step=1,
            help=description,
            key=f"{key_prefix}_{column}",
        )
    else:
        step = 0.01 if column in {"longitude", "latitude"} else 0.1
        value = min(max(default, minimum), maximum)
        result = st.number_input(
            column.replace("_", " ").title(),
            min_value=float(minimum),
            max_value=float(maximum),
            value=float(value),
            step=step,
            format="%.4f",
            help=description,
            key=f"{key_prefix}_{column}",
        )
    return result


def _page_prediction(
    dataset: pd.DataFrame,
    statistics: dict[str, object],
    models: ModelSuite,
    ranges: dict[str, tuple[float, float]],
) -> None:
    st.title("Property Price Prediction")
    st.write(
        "Choose a regression model and provide a district-level input. Defaults "
        "are derived from the dataset; numeric controls are bounded by its "
        "observed feature ranges."
    )
    st.info(
        "These are estimates based on historical California census-block data. "
        "They are not current market estimates or valuations of individual homes."
    )

    model_choice = st.selectbox(
        "Regression model",
        ("Simple Linear Regression", "Multiple Linear Regression"),
        help="The simple model uses median income; the multiple model uses all features.",
        key="prediction_model",
    )
    summary = statistics["numeric_summary"]
    defaults = {
        column: float(summary.loc[column, "50%"])
        for column in NUMERIC_INPUT_COLUMNS
    }

    with st.form("property_prediction_form"):
        inputs: dict[str, object] = {}
        if model_choice == "Simple Linear Regression":
            income = _number_input(
                SIMPLE_FEATURE,
                ranges,
                defaults,
                "simple",
            )
            inputs[SIMPLE_FEATURE] = income
            minimum, maximum = ranges[SIMPLE_FEATURE]
            st.caption(
                f"Observed dataset range: {minimum:.4f} to {maximum:.4f}. "
                "Income is in tens of thousands of US dollars."
            )
        else:
            st.markdown("#### Location and housing details")
            columns = st.columns(2)
            for index, column in enumerate(NUMERIC_INPUT_COLUMNS):
                with columns[index % len(columns)]:
                    inputs[column] = _number_input(
                        column,
                        ranges,
                        defaults,
                        "multiple",
                    )

            categories = models.ocean_proximity_options
            category_counts = dataset[CATEGORICAL_COLUMN].value_counts()
            default_category = str(category_counts.index[0])
            inputs[CATEGORICAL_COLUMN] = st.selectbox(
                "Ocean proximity",
                options=categories,
                index=categories.index(default_category),
                help=(
                    "Category assigned to the census block. It is encoded "
                    "using the notebook's drop-first one-hot scheme."
                ),
                key="multiple_ocean_proximity",
            )

        submitted = st.form_submit_button(
            "Predict property price",
            type="primary",
            width="stretch",
        )

    if submitted:
        try:
            if model_choice == "Simple Linear Regression":
                prediction = predict_simple(models, inputs[SIMPLE_FEATURE])
            else:
                prediction = predict_multiple(models, inputs)
        except (TypeError, ValueError, KeyError) as error:
            st.error(f"Could not calculate a prediction: {error}")
        else:
            with st.container(border=True):
                st.metric(
                    "Estimated median house value",
                    f"${prediction:,.2f} USD",
                )
                st.caption(
                    "This is a model estimate for a census-block profile, not "
                    "a current individual-property valuation."
                )


def _comparison_table(models: ModelSuite) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Model": (
                "Simple Linear Regression",
                "Multiple Linear Regression",
            ),
            "MAE (USD)": (
                models.simple_metrics["MAE"],
                models.multiple_metrics["MAE"],
            ),
            "MSE (USD²)": (
                models.simple_metrics["MSE"],
                models.multiple_metrics["MSE"],
            ),
            "RMSE (USD)": (
                models.simple_metrics["RMSE"],
                models.multiple_metrics["RMSE"],
            ),
            "R²": (
                models.simple_metrics["R2 Score"],
                models.multiple_metrics["R2 Score"],
            ),
        }
    )


def _page_performance(models: ModelSuite) -> None:
    st.title("Model Performance")
    st.write(
        "Metrics below are recalculated from predictions on the notebook's "
        "held-out test split. Lower error metrics and a higher R² are generally "
        "preferred when comparing these models."
    )

    table = _comparison_table(models)
    best_model = table.loc[table["R²"].idxmax(), "Model"]
    best_r2 = float(table["R²"].max())
    st.success(
        f"Highest test-set R²: **{best_model}** ({best_r2:.4f}). "
        "R² is not prediction accuracy."
    )
    st.dataframe(
        table.style.format(
            {
                "MAE (USD)": "${:,.2f}",
                "MSE (USD²)": "{:,.2f}",
                "RMSE (USD)": "${:,.2f}",
                "R²": "{:.4f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    st.subheader("Error metric comparison")
    error_metrics = (
        ("MAE (USD)", "Mean Absolute Error"),
        ("MSE (USD²)", "Mean Squared Error"),
        ("RMSE (USD)", "Root Mean Squared Error"),
    )
    figure, axes = plt.subplots(1, 3, figsize=(13, 4))
    colors = ("#1f5a94", "#7d91a8")
    for axis, (metric, title) in zip(axes, error_metrics):
        bars = axis.bar(
            table["Model"],
            table[metric],
            color=colors,
            width=0.62,
        )
        axis.set_title(title, fontsize=11, pad=12)
        axis.set_ylabel(metric)
        axis.tick_params(axis="x", labelrotation=15, labelsize=8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.bar_label(bars, fmt="%.2g", padding=3, fontsize=8)
    figure.tight_layout()
    st.pyplot(figure, width="stretch")
    plt.close(figure)

    st.subheader("R² comparison")
    r2_figure, r2_axis = plt.subplots(figsize=(8, 3.8))
    r2_bars = r2_axis.bar(
        table["Model"],
        table["R²"],
        color=colors,
        width=0.55,
    )
    r2_axis.set_ylabel("R² score")
    r2_axis.set_ylim(0, 1)
    r2_axis.set_title("Test-set R² (higher is better)")
    r2_axis.tick_params(axis="x", labelrotation=8)
    r2_axis.spines[["top", "right"]].set_visible(False)
    r2_axis.bar_label(r2_bars, fmt="%.4f", padding=3)
    r2_figure.tight_layout()
    st.pyplot(r2_figure, width="stretch")
    plt.close(r2_figure)

    st.subheader("What the metrics mean")
    definitions = st.columns(2)
    with definitions[0]:
        st.markdown(
            "- **MAE:** average absolute difference between predicted and "
            "observed values, in USD.\n"
            "- **MSE:** average squared difference; large errors count more, "
            "and units are USD squared."
        )
    with definitions[1]:
        st.markdown(
            "- **RMSE:** square root of MSE; an error measure in USD that "
            "penalizes larger misses.\n"
            "- **R²:** proportion of test-set target variation explained by "
            "the model. It is not prediction accuracy."
        )


def _page_analysis(
    dataset: pd.DataFrame,
    statistics: dict[str, object],
) -> None:
    st.title("Dataset Analysis")
    st.write(
        "Explore the project data used for both model training and the "
        "dashboard's example input ranges."
    )

    row_count, column_count = dataset.shape
    total_missing = int(dataset.isna().sum().sum())
    cards = st.columns(3)
    with cards[0]:
        _metric_card("Rows", f"{row_count:,}")
    with cards[1]:
        _metric_card("Columns", str(column_count))
    with cards[2]:
        _metric_card("Missing values", f"{total_missing:,}")

    st.subheader("Dataset preview")
    st.dataframe(dataset.head(10), hide_index=True, width="stretch")

    st.subheader("Column descriptions")
    descriptions = pd.DataFrame(
        [
            {"Column": column, "Description": COLUMN_DESCRIPTIONS[column]}
            for column in dataset.columns
        ]
    )
    st.dataframe(descriptions, hide_index=True, width="stretch")

    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.subheader("Missing values by column")
        missing = (
            dataset.isna()
            .sum()
            .rename_axis("Column")
            .reset_index(name="Missing values")
        )
        st.dataframe(missing, hide_index=True, width="stretch")
    with chart_right:
        st.subheader("Descriptive statistics")
        st.dataframe(
            statistics["numeric_summary"].style.format("{:,.2f}"),
            width="stretch",
        )

    st.subheader("Numeric feature correlation")
    correlation = dataset.corr(numeric_only=True)
    heatmap, axis = plt.subplots(figsize=(10, 7))
    sns.heatmap(
        correlation,
        cmap="vlag",
        center=0,
        annot=True,
        fmt=".2f",
        linewidths=0.35,
        ax=axis,
        cbar_kws={"label": "Pearson correlation"},
    )
    axis.set_title("Correlation between numeric columns")
    heatmap.tight_layout()
    st.pyplot(heatmap, width="stretch")
    plt.close(heatmap)

    st.subheader("Property value distribution")
    price_figure, price_axis = plt.subplots(figsize=(9, 4))
    sns.histplot(
        data=dataset,
        x=TARGET_COLUMN,
        bins=35,
        color="#1f5a94",
        ax=price_axis,
    )
    price_axis.set_title("Distribution of median house values")
    price_axis.set_xlabel("Median house value (USD)")
    price_axis.set_ylabel("Census-block count")
    price_axis.spines[["top", "right"]].set_visible(False)
    price_figure.tight_layout()
    st.pyplot(price_figure, width="stretch")
    plt.close(price_figure)

    st.subheader("Median income and house value")
    sample_size = min(3_000, len(dataset))
    scatter_data = dataset.sample(n=sample_size, random_state=42)
    scatter_figure, scatter_axis = plt.subplots(figsize=(9, 4.5))
    scatter_axis.scatter(
        scatter_data[SIMPLE_FEATURE],
        scatter_data[TARGET_COLUMN],
        alpha=0.3,
        s=14,
        color="#1f5a94",
        edgecolors="none",
    )
    scatter_axis.set_title(
        f"Median income and median house value (sample of {sample_size:,})"
    )
    scatter_axis.set_xlabel("Median income (tens of thousands of USD)")
    scatter_axis.set_ylabel("Median house value (USD)")
    scatter_axis.spines[["top", "right"]].set_visible(False)
    scatter_figure.tight_layout()
    st.pyplot(scatter_figure, width="stretch")
    plt.close(scatter_figure)

    st.subheader("Ocean proximity distribution")
    category_order = dataset[CATEGORICAL_COLUMN].value_counts().index
    category_figure, category_axis = plt.subplots(figsize=(9, 4))
    sns.countplot(
        data=dataset,
        x=CATEGORICAL_COLUMN,
        order=category_order,
        color="#527da5",
        ax=category_axis,
    )
    category_axis.set_title("Census blocks by ocean proximity")
    category_axis.set_xlabel("Ocean proximity")
    category_axis.set_ylabel("Census-block count")
    category_axis.tick_params(axis="x", labelrotation=20)
    category_axis.spines[["top", "right"]].set_visible(False)
    category_figure.tight_layout()
    st.pyplot(category_figure, width="stretch")
    plt.close(category_figure)


def _page_about() -> None:
    st.title("About the Project")
    st.markdown("**Project:** Property Price Prediction using Linear Regression")
    st.markdown("**Student:** Chandni Dewangan")
    st.markdown(
        "**Objective:** Compare a one-feature and a multiple-feature linear "
        "regression baseline for estimating historical California "
        "census-block median house values."
    )
    st.markdown(
        "**Repository:** [Chandni-17/Property-Price-Prediction]"
        "(https://github.com/Chandni-17/Property-Price-Prediction)"
    )

    st.subheader("Technologies")
    st.write(
        "Python 3.12.2, Streamlit 1.68.0, pandas, NumPy, scikit-learn, "
        "Matplotlib, and Seaborn."
    )

    st.subheader("Machine-learning methodology")
    st.markdown(
        "- **Simple Linear Regression:** uses `median_income` to estimate "
        "`median_house_value`.\n"
        "- **Multiple Linear Regression:** uses the eight numeric inputs and "
        "one-hot encoded `ocean_proximity` categories.\n"
        "- **Baseline evaluation:** 80/20 train-test split with "
        "`random_state=42`; results are calculated from the test split.\n"
        "- **Preprocessing:** median imputation for `total_bedrooms` and "
        "`get_dummies(drop_first=True)` for ocean proximity."
    )

    st.subheader("Project workflow")
    st.write(
        "Load and validate the CSV → prepare features using the notebook "
        "methodology → train and compare the two regression models → explore "
        "the data and request an estimate."
    )

    st.subheader("Interpretation and limitations")
    st.warning(
        "The original preprocessing calculates the `total_bedrooms` median "
        "and discovers category levels before the train-test split. This "
        "allows test-set information into preprocessing; it is retained only "
        "to preserve the academic baseline."
    )
    st.markdown(
        "- The random row split does not test transfer to geographically "
        "separate areas; nearby census blocks can be correlated.\n"
        "- Features and targets describe census-block aggregates, not "
        "individual homes.\n"
        "- Target values are capped at $500,001 in this dataset.\n"
        "- These historical estimates should not be used as current "
        "individual property valuations."
    )
    with st.expander("Full baseline limitations"):
        for limitation in BASELINE_LIMITATIONS:
            st.markdown(f"- {limitation}")


st.markdown(
    """
    <style>
    .block-container {padding-top: 1.8rem; padding-bottom: 2.5rem;}
    h1, h2, h3 {letter-spacing: -0.02em;}
    [data-testid="stMetric"] {
        background: var(--secondary-background-color);
        border: 1px solid rgba(100, 116, 139, 0.22);
        border-radius: 0.65rem;
        padding: 0.8rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

try:
    dataset = get_cached_dataset()
    models = get_cached_models()
    statistics = get_cached_statistics()
    input_ranges = get_cached_input_ranges()
except (FileNotFoundError, OSError, TypeError, ValueError) as error:
    st.error(
        "The dashboard could not load its dataset or initialize the baseline "
        "models. Check that `Data_file.csv` is present and valid."
    )
    st.caption(f"Details: {error}")
    st.stop()

with st.sidebar:
    st.title("Housing Insights")
    st.caption("Property Price Prediction")
    st.radio(
        "Navigation",
        options=PAGES,
        key="selected_page",
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("Historical California housing data")

selected_page = st.session_state.get("selected_page", PAGE_OVERVIEW)
if selected_page == PAGE_OVERVIEW:
    _page_overview(dataset, statistics, models)
elif selected_page == PAGE_PREDICTION:
    _page_prediction(dataset, statistics, models, input_ranges)
elif selected_page == PAGE_PERFORMANCE:
    _page_performance(models)
elif selected_page == PAGE_ANALYSIS:
    _page_analysis(dataset, statistics)
else:
    _page_about()
