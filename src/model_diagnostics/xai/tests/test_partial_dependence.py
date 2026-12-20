import copy
import sys
import warnings

import numpy as np
import polars as pl
import pytest
from numpy.testing import assert_allclose, assert_equal
from packaging.version import Version
from polars.testing import assert_frame_equal
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.inspection import partial_dependence

from model_diagnostics._utils.array import (
    get_second_dimension,
    is_pandas_df,
    is_pyarrow_table,
    safe_index_rows,
)
from model_diagnostics._utils.binning import compute_grid
from model_diagnostics._utils.test_helper import SkipContainer, pd_DataFrame
from model_diagnostics.calibration import compute_marginal
from model_diagnostics.xai import compute_partial_dependence


@pytest.mark.parametrize("grid_auto", [False, True])
@pytest.mark.parametrize("n_max", [None, 50])
@pytest.mark.parametrize("weights", [None, True])
@pytest.mark.parametrize("feature_type", ["numeric", "cat", "enum", "string"])
@pytest.mark.parametrize("data_container", ["list", "pandas", "polars", "pyarrow"])
def test_compute_partial_dependence(
    grid_auto, n_max, weights, feature_type, data_container
):
    """Test compute_partial_dependence vs scikit-learn version."""
    try:
        pandas = sys.modules["pandas"]
    except KeyError:
        pandas = None
    try:
        pyarrow = sys.modules["pyarrow"]
    except KeyError:
        pyarrow = None
    if data_container == "pandas" and pandas is None:
        pytest.skip()
    if data_container == "pyarrow" and pyarrow is None:
        pytest.skip()

    n_obs = 100
    n_bins = 10
    X = pl.DataFrame(
        {
            "a": np.arange(n_obs) % n_bins,
            "b": np.sin(np.arange(n_obs)),
        }
    )
    if feature_type == "cat":
        dtype = pl.Categorical
        X = X.with_columns(pl.col("a").cast(pl.Utf8).cast(dtype))
        cat_index = [0]
    elif feature_type == "enum":
        dtype = pl.Enum(categories=X.get_column("a").unique().cast(pl.Utf8))
        if Version(pl.__version__) < Version("2.0"):
            X = X.with_columns(pl.col("a").cast(dtype))
        else:
            X = X.with_columns(pl.col("a").cat.to(dtype))
        cat_index = [0]
    elif feature_type == "string":
        dtype = pl.Utf8
        X = X.with_columns(pl.col("a").cast(dtype))
        cat_index = [0]
    else:
        cat_index = None

    X_orig = X.clone()
    # FIXME: scikit-learn >= 1.5
    # Because of https://github.com/scikit-learn/scikit-learn/pull/28521, 1.4 is not
    # enough.
    # Convert X to something scikit-learn can work with, i.e. numpy and pandas.
    if pandas is None:
        if feature_type in ["cat", "enum"]:
            pytest.skip()
        else:
            X_skl = X.to_numpy()
    elif pyarrow is None:
        if feature_type in ["cat", "enum"]:
            # FIXME: pyarrow not installed
            # pytest.skip()
            X_skl = pandas.DataFrame(
                {
                    "a": pandas.Series(
                        X["a"].cast(pl.Utf8).to_numpy(), dtype="category"
                    ),
                    "b": X["b"].to_numpy(),
                }
            )
        else:
            X_skl = pandas.api.interchange.from_dataframe(X)
    else:
        X_skl = X.to_pandas()

    if feature_type == "numeric" and pandas is not None:
        # scikit-learn does not like integers in partial dependence
        X_skl["a"] = 1.0 * X_skl["a"]

    if grid_auto:
        grid = X.get_column("a").unique().sort()
        # Make sure grid is the same data container as X.
        if data_container == "list":
            X = [list(row.values()) for row in X.to_dicts()]
            grid = grid.to_list()
        elif data_container == "pandas":
            X = X_skl
            if pyarrow is None:
                grid = X_skl["a"].unique()
                # Distunguish numpy array and ExtensionArray.
                if isinstance(grid, np.ndarray):
                    grid.sort()
                else:
                    grid = grid.sort_values()
            else:
                grid = grid.to_pandas()
        elif data_container == "pyarrow":
            X = X.to_arrow()
            grid = grid.to_arrow()
    else:
        grid = n_bins

    if weights is not None:
        weights = np.ones(n_obs)

    def predict(X):
        a = get_second_dimension(X, 0)
        b = get_second_dimension(X, 1)
        if is_pyarrow_table(X) and feature_type in ["cat", "enum"]:
            a = a.cast(pyarrow.float64())
        if hasattr(a, "to_numpy"):
            a = a.to_numpy()
            b = b.to_numpy()
        a = a.astype(float)
        return a + 2 * b + 3 * a * b

    rng = np.random.default_rng(123) if n_max is not None else None

    pd_values = compute_partial_dependence(
        pred_fun=predict,
        X=X,
        features=0,
        grid=grid,
        weights=weights,
        n_max=n_max,
        rng=rng,
    )

    if not grid_auto:
        grid = compute_grid(get_second_dimension(X, 0), n=n_bins)

    class ModelWrapPredict(RegressorMixin, BaseEstimator):
        def fit(self, X):
            self.is_fitted_ = True
            return self

        def predict(self, X):
            return predict(X)

    model = ModelWrapPredict().fit(X)
    if n_max is not None and n_max < n_obs:
        # This mimicks the subsampling in compute_partial_dependence.
        rng = np.random.default_rng(123)  # exact same as above
        row_indices = rng.choice(n_obs, size=n_max, replace=False)
        X_skl = safe_index_rows(X_skl, row_indices)

    with warnings.catch_warnings():
        warnings.simplefilter(action="ignore", category=DeprecationWarning)
        pd_sklearn = partial_dependence(
            estimator=model, X=X_skl, features=0, categorical_features=cat_index
        )

    if feature_type == "numeric":
        assert_allclose(grid, pd_sklearn["grid_values"][0])
    else:
        assert_equal(grid, pd_sklearn["grid_values"][0])
    assert_allclose(pd_values, pd_sklearn["average"][0])

    # Check that X was not modified on the way.
    if not (is_pandas_df(X) and isinstance(X["a"].dtype, pandas.CategoricalDtype)):
        assert_frame_equal(
            X_orig, pl.DataFrame(X, schema=["a", "b"], orient="row"), check_dtypes=False
        )


@pytest.mark.parametrize(
    "X",
    [
        np.array([[0, 0], [1, 1], [2, 0], [3, 1]]),
        pd_DataFrame({"a": [0, 1, 2, 3], "b": [0, 1, 0, 1]}, index=[7, 2, 9, 3]),
        pl.DataFrame({"a": [0, 1, 2, 3], "b": [0, 1, 0, 1]}),
    ],
)
@pytest.mark.parametrize("weights", [None, [1, 2, 3, 4]])
@pytest.mark.parametrize("n_max", [None, 3])
def test_partial_dependence_fractional_grid_for_integer_features(X, weights, n_max):
    """Integer storage must not round the grid used to evaluate a numeric model."""
    if isinstance(X, SkipContainer):
        pytest.skip("pandas not available")
    original = copy.deepcopy(X)
    grid = np.array([0.5, 2.5])
    background = np.array([0, 1, 0, 1])
    w = None if weights is None else np.array(weights)
    if n_max is not None:
        rows = np.random.default_rng(123).choice(4, size=n_max, replace=False)
        background = background[rows]
        if w is not None:
            w = w[rows]
    expected = 2 * grid + 3 * np.average(background, weights=w)

    def predict(x):
        return 2 * np.asarray(get_second_dimension(x, 0)) + 3 * np.asarray(
            get_second_dimension(x, 1)
        )

    result = compute_partial_dependence(
        predict, X, features=0, grid=grid, weights=weights, n_max=n_max, rng=123
    )
    assert_allclose(result, expected)

    # Marginal diagnostics automatically evaluate at the fractional bin means.
    marginal = compute_marginal(
        y_obs=predict(X),
        y_pred=predict(X),
        X=X,
        feature_name=0,
        predict_function=predict,
        weights=weights,
        n_bins=2,
        bin_method="uniform",
        n_max=n_max,
        rng=123,
    )
    assert_allclose(marginal[:, 0], grid)
    assert_allclose(marginal["partial_dependence"], expected)
    if is_pandas_df(X):
        sys.modules["pandas"].testing.assert_frame_equal(X, original)
    elif isinstance(X, pl.DataFrame):
        assert_frame_equal(X, original)
    else:
        assert_equal(X, original)
        assert X.dtype == original.dtype


@pytest.mark.parametrize(
    "background",
    [
        np.array([2**53 + 1, 2**53 + 3], dtype=np.int64),
        np.array([-(2**53 + 1), -(2**53 + 3)], dtype=np.int64),
        np.array([2**64 - 1, 2**64 - 3], dtype=np.uint64),
    ],
)
def test_partial_dependence_preserves_untouched_large_integers(background):
    """Promoting a grid must not change predictions through other columns."""
    X = np.column_stack((np.array([0, 1], dtype=background.dtype), background))

    def predict(x):
        assert_equal(np.asarray(x[:, 1], dtype=object), background.astype(object))
        parity = np.array([int(v) % 2 for v in x[:, 1]], dtype=float)
        return np.asarray(x[:, 0], dtype=float) + parity

    result = compute_partial_dependence(predict, X, 0, grid=[0.5], n_max=None)
    assert_allclose(result, [1.5])
    assert_equal(X[:, 1], background)


def test_partial_dependence_preserves_numeric_categories():
    pandas = sys.modules.get("pandas")
    if pandas is None:
        pytest.skip("pandas not available")
    X = pandas.DataFrame({"a": pandas.Categorical([0, 1, 0, 1])})

    def predict(x):
        assert x["a"].dtype == X["a"].dtype
        return np.ones(len(x))

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Constructing a Categorical with a dtype and values"
        )
        result = compute_partial_dependence(predict, X, 0, grid=[0.5], n_max=None)
    assert_allclose(result, [1])
