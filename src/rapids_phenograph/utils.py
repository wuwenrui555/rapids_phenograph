from pathlib import Path

import cudf
import cuml


def generate_dummy_data(
    n_samples=5000000,
    n_features=20,
    centers=30,
    cluster_std=3.0,
    output_f="dummy_data.csv",
):
    """
    Generate synthetic blob data for testing clustering algorithms.

    Creates a dataset with multiple Gaussian clusters and saves it as a CSV file.
    This is useful for benchmarking and testing the clustering pipeline.

    Parameters
    ----------
    n_samples : int, default=5,000,000
        Number of samples to generate.
    n_features : int, default=20
        Number of features for each sample.
    centers : int, default=30
        Number of cluster centers (true clusters in the data).
    cluster_std : float, default=3.0
        Standard deviation of the Gaussian clusters.
    output_f : str or None, default="dummy_data.csv"
        Path to save the generated data as a CSV file. If None, the data is not
        saved as file but returned as a DataFrame.

    Returns
    -------
    cudf.DataFrame or None
        Returns the generated data as a DataFrame if output_f is None;
        otherwise, saves the data to the specified path.

    Examples
    --------
    >>> generate_dummy_data(n_samples=10000, n_features=10, centers=5)
    """
    X, y = cuml.make_blobs(n_samples, n_features, centers, cluster_std)
    columns = [f"feature{i + 1}" for i in range(n_features)]
    df = cudf.DataFrame(X, columns=columns).astype("float32")
    df["label"] = y.astype(int)

    if output_f is None:
        return df
    else:
        output_f = Path(output_f)
        output_f.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_f, index=False)
