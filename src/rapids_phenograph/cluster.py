"""
GPU-accelerated graph-based clustering using RAPIDS cuGraph and cuML.

This module implements a Leiden clustering pipeline based on k-nearest neighbor
graphs and Jaccard similarity, leveraging NVIDIA GPUs for acceleration.
"""

import os
import time
from pathlib import Path

import cudf
import cugraph
import cugraph.dask.comms.comms as Comms
import cuml
import cupy as cp
import dask_cudf
from cuml.dask.neighbors import NearestNeighbors as DaskNN
from cuml.neighbors import NearestNeighbors as NN
from dask.distributed import Client
from dask_cuda import LocalCUDACluster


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


def start_cluster():
    """
    Initialize a local multi-GPU Dask cluster with CUDA support.

    Creates a LocalCUDACluster and establishes communication between GPUs
    using the Dask-CUDA communication framework.

    Returns
    -------
    cluster : LocalCUDACluster
        The initialized CUDA cluster.
    client : dask.distributed.Client
        The Dask client connected to the cluster.

    Examples
    --------
    >>> cluster, client = start_cluster()
    >>> # Use cluster for distributed computation
    >>> kill_cluster(cluster, client)
    """
    cluster = LocalCUDACluster()
    client = Client(cluster)
    Comms.initialize(p2p=True)
    return cluster, client


def kill_cluster(cluster, client):
    """
    Shut down the Dask CUDA cluster and clean up resources.

    Destroys GPU communications, closes the client connection, and
    terminates the cluster.

    Parameters
    ----------
    cluster : LocalCUDACluster
        The CUDA cluster to shut down.
    client : dask.distributed.Client
        The Dask client to close.

    Returns
    -------
    None

    Examples
    --------
    >>> cluster, client = start_cluster()
    >>> kill_cluster(cluster, client)
    """
    Comms.destroy()
    client.close()
    cluster.close()


def compute_and_cache_knn_edgelist(
    input_csv_path, knn_edgelist_path, features, n_neighbors, client=None
):
    """
    Compute k-nearest neighbor graph and cache it as a Parquet file.

    This function builds a k-NN graph from the input features using either
    single-GPU or distributed multi-GPU computation. The resulting edge list
    is saved for reuse in subsequent pipeline steps.

    Parameters
    ----------
    input_csv_path : str
        Path to the input CSV file containing feature data.
    knn_edgelist_path : str
        Path where the k-NN edge list will be saved (Parquet format).
    features : list of str
        List of column names to use as features for k-NN computation.
    n_neighbors : int
        Number of nearest neighbors to find for each point.
    client : dask.distributed.Client, optional
        Dask client for distributed computation. If None, uses single GPU.

    Returns
    -------
    None
        Saves the k-NN edge list to disk at knn_edgelist_path.

    Notes
    -----
    - The edge list excludes self-loops (each node to itself).
    - For distributed computation, results are gathered from all GPUs.
    - Output format: DataFrame with columns ['src', 'dst'] representing edges.

    Examples
    --------
    >>> compute_and_cache_knn_edgelist(
    ...     'data.csv',
    ...     'knn_edges.parquet',
    ...     ['feature1', 'feature2'],
    ...     n_neighbors=30
    ... )
    """
    print(f"Computing and caching {n_neighbors}NN edgelist: {knn_edgelist_path}")

    if client:
        # Distributed multi-GPU computation
        chunksize = cugraph.dask.get_chunksize(input_csv_path)
        X = dask_cudf.read_csv(input_csv_path, chunksize=chunksize)
        X = X.loc[:, features].astype("float32")
        model = DaskNN(n_neighbors=n_neighbors + 1, client=client)
    else:
        # Single GPU computation
        X = cudf.read_csv(input_csv_path)
        X = X.loc[:, features].astype("float32")
        model = NN(n_neighbors=n_neighbors + 1)

    model.fit(X)

    n_vertices = X.shape[0].compute() if client else X.shape[0]

    # Get k-NN indices and exclude self index (first column)
    knn_edgelist = model.kneighbors(X, return_distance=False).loc[:, 1:]

    if client:
        # Gather results from all GPUs and reset index
        knn_edgelist = knn_edgelist.compute().reset_index(drop=True)

    # Convert wide format (one row per vertex) to long format (one row per edge)
    knn_edgelist = knn_edgelist.melt(var_name="knn", value_name="dst")
    knn_edgelist = knn_edgelist.reset_index().rename(columns={"index": "src"})
    knn_edgelist = knn_edgelist.loc[:, ["src", "dst"]]

    # Normalize source indices to avoid issues with transposed data
    knn_edgelist["src"] = knn_edgelist["src"] % n_vertices

    knn_edgelist.to_parquet(knn_edgelist_path)


def compute_and_cache_jac_edgelist(
    knn_edgelist_path, jac_edgelist_path, distributed=False
):
    """
    Compute Jaccard similarity for k-NN graph edges and cache results.

    Jaccard similarity measures the overlap between the neighborhoods of
    connected nodes, providing edge weights that reflect structural similarity.

    Parameters
    ----------
    knn_edgelist_path : str
        Path to the cached k-NN edge list (Parquet format).
    jac_edgelist_path : str
        Path where the Jaccard edge list will be saved (Parquet format).
    distributed : bool, default=False
        Whether to use distributed computation (currently not fully supported).

    Returns
    -------
    None
        Saves the Jaccard-weighted edge list to disk at jac_edgelist_path.

    Notes
    -----
    As of RAPIDS 23.12, Jaccard similarity does not have a distributed
    GPU implementation, so distributed=True may not provide benefits.

    Examples
    --------
    >>> compute_and_cache_jac_edgelist(
    ...     'knn_edges.parquet',
    ...     'jaccard_edges.parquet'
    ... )
    """
    print(f"Computing and caching jaccard edgelist: {jac_edgelist_path}")
    knn_graph = load_knn_graph(knn_edgelist_path, distributed)
    jac_graph = cugraph.jaccard(knn_graph)
    jac_graph.to_parquet(jac_edgelist_path)


def load_knn_graph(knn_edgelist_path, distributed=False):
    """
    Load a k-NN graph from a cached edge list.

    Parameters
    ----------
    knn_edgelist_path : str
        Path to the k-NN edge list file (Parquet format).
    distributed : bool, default=False
        Whether to load as a distributed graph across multiple GPUs.

    Returns
    -------
    G : cugraph.Graph
        The loaded k-NN graph.

    Examples
    --------
    >>> G = load_knn_graph('knn_edges.parquet')
    >>> print(G.number_of_vertices())
    """
    G = cugraph.Graph()
    if distributed:
        knn_edgelist = dask_cudf.read_parquet(knn_edgelist_path, split_row_groups=True)
        G.from_dask_cudf_edgelist(knn_edgelist, source="src", destination="dst")
    else:
        knn_edgelist = cudf.read_parquet(knn_edgelist_path)
        G.from_cudf_edgelist(knn_edgelist, source="src", destination="dst")
    return G


def load_jac_graph(jac_edgelist_path, distributed=False):
    """
    Load a Jaccard-weighted graph from a cached edge list.

    This function handles different column naming conventions that may appear
    in Jaccard edge lists from different RAPIDS versions.

    Parameters
    ----------
    jac_edgelist_path : str
        Path to the Jaccard edge list file (Parquet format).
    distributed : bool, default=False
        Whether to load as a distributed graph across multiple GPUs.

    Returns
    -------
    G : cugraph.Graph
        The loaded Jaccard-weighted graph with edge attribute 'jaccard_coeff'.

    Notes
    -----
    RAPIDS 23.12 introduced changes to column naming in Jaccard output.
    This function automatically detects and handles different formats:
    - 'first'/'second' columns are renamed to 'src'/'dst'
    - 'source'/'destination' columns are renamed to 'src'/'dst'

    Examples
    --------
    >>> G = load_jac_graph('jaccard_edges.parquet')
    >>> print(G.number_of_edges())
    """
    G = cugraph.Graph()
    if distributed:
        jac_edgelist = dask_cudf.read_parquet(jac_edgelist_path, split_row_groups=True)
    else:
        jac_edgelist = cudf.read_parquet(jac_edgelist_path)

    # Handle different column naming conventions across RAPIDS versions
    print(f"DEBUG: Jaccard edgelist columns: {jac_edgelist.columns.tolist()}")

    if "first" in jac_edgelist.columns and "second" in jac_edgelist.columns:
        jac_edgelist = jac_edgelist.rename(columns={"first": "src", "second": "dst"})
    elif "source" in jac_edgelist.columns and "destination" in jac_edgelist.columns:
        jac_edgelist = jac_edgelist.rename(
            columns={"source": "src", "destination": "dst"}
        )

    if distributed:
        G.from_dask_cudf_edgelist(
            jac_edgelist, source="src", destination="dst", edge_attr="jaccard_coeff"
        )
    else:
        G.from_cudf_edgelist(
            jac_edgelist, source="src", destination="dst", edge_attr="jaccard_coeff"
        )
    return G


def sort_by_size(clusters, min_size):
    """
    Relabel clusters in descending order of size and filter small clusters.

    This function reassigns cluster labels so that:
    1. The largest cluster gets label 0
    2. The second-largest gets label 1, and so on
    3. Clusters smaller than min_size are assigned label -1 (noise)

    Parameters
    ----------
    clusters : array-like
        Array of cluster labels (numpy or cupy array).
    min_size : int
        Minimum cluster size. Clusters with fewer members are labeled as -1.

    Returns
    -------
    relabeled : cupy.ndarray
        Array of cluster labels re-ordered by cluster size.

    Notes
    -----
    Adapted from https://github.com/jacoblevine/PhenoGraph

    Examples
    --------
    >>> clusters = cp.array([0, 0, 1, 1, 1, 2, 2, 2, 2, 3])
    >>> relabeled = sort_by_size(clusters, min_size=3)
    >>> print(relabeled)
    # Cluster 2 (size 4) -> 0, Cluster 1 (size 3) -> 1,
    # Cluster 0 (size 2) -> -1, Cluster 3 (size 1) -> -1
    """
    relabeled = cp.zeros(clusters.shape, dtype=int)
    _, counts = cp.unique(clusters, return_counts=True)

    # Sort clusters by size in descending order
    o = cp.argsort(counts)[::-1]

    # Relabel clusters based on size
    for i, c in enumerate(o):
        if counts[c] > min_size:
            relabeled[clusters == c] = i
        else:
            # Mark small clusters as noise
            relabeled[clusters == c] = -1

    return relabeled


def cluster(
    input_csv_path,
    features,
    n_neighbors=30,
    distributed_knn=True,
    distributed_graphs=False,
    min_size=10,
):
    """
    Perform GPU-accelerated Leiden clustering on high-dimensional data.

    This function implements a complete clustering pipeline:
    1. Compute k-nearest neighbor graph
    2. Calculate Jaccard similarity between neighbors
    3. Run Leiden community detection
    4. Filter and relabel clusters by size

    The pipeline uses caching to avoid recomputation of expensive steps.
    Intermediate results (k-NN and Jaccard graphs) are saved as Parquet files.

    Parameters
    ----------
    input_csv_path : str
        Path to input CSV file containing features and optional labels.
    features : list of str
        List of column names to use as features for clustering.
    n_neighbors : int, default=30
        Number of nearest neighbors for graph construction.
        Higher values create denser graphs but increase computation time.
    distributed_knn : bool, default=True
        Whether to use distributed multi-GPU computation for k-NN.
        Set to False for small datasets or single-GPU systems.
    distributed_graphs : bool, default=False
        Whether to use distributed graph operations.
        Currently not fully supported for Jaccard and Leiden.
    min_size : int, default=10
        Minimum cluster size. Clusters with fewer members are labeled as -1.

    Returns
    -------
    df : cudf.DataFrame
        DataFrame containing all original columns plus a 'cluster' column
        with integer cluster assignments (or -1 for noise points).

    Notes
    -----
    **RAPIDS Version Compatibility:**
    - As of RAPIDS 23.12, Jaccard similarity and Leiden clustering do not
      have distributed GPU implementations.
    - Distributed Louvain clustering is available if you encounter memory
      issues with Leiden on a single GPU.
    - Future RAPIDS versions may add distributed support for these algorithms.

    **Performance Tips:**
    - For datasets < 10M points: use distributed_knn=False
    - For datasets > 10M points: use distributed_knn=True
    - Increase n_neighbors for more detailed cluster structure
    - Decrease n_neighbors for faster computation

    **Caching:**
    Intermediate files are saved with names derived from input_csv_path:
    - {basename}_{n_neighbors}NN_edgelist.parquet
    - {basename}_{n_neighbors}NN_edgelist_jaccard.parquet
    - {basename}_{n_neighbors}NN_leiden.parquet (final output)

    Examples
    --------
    >>> # Basic usage with default parameters
    >>> df = cluster('data.csv', features=['feature1', 'feature2'])
    >>> print(df['cluster'].value_counts())

    >>> # Custom parameters for large dataset
    >>> df = cluster(
    ...     'large_data.csv',
    ...     features=['f1', 'f2', 'f3', 'f4'],
    ...     n_neighbors=50,
    ...     distributed_knn=True,
    ...     min_size=20
    ... )

    >>> # Single GPU for small dataset
    >>> df = cluster(
    ...     'small_data.csv',
    ...     features=['x', 'y'],
    ...     n_neighbors=15,
    ...     distributed_knn=False,
    ...     min_size=5
    ... )
    """
    tic = time.time()

    # Generate output file paths based on input filename
    knn_edgelist_path = os.path.basename(input_csv_path).rsplit(".", 1)[0]
    knn_edgelist_path = f"{knn_edgelist_path}_{n_neighbors}NN_edgelist.parquet"

    jac_edgelist_path = os.path.basename(knn_edgelist_path).rsplit(".", 1)[0]
    jac_edgelist_path = f"{jac_edgelist_path}_jaccard.parquet"

    subtic = time.time()

    # Check if Jaccard graph is already cached
    if os.path.exists(jac_edgelist_path):
        print(f"Loading cached jaccard edgelist into graph: {jac_edgelist_path}")
        jac_graph = load_jac_graph(jac_edgelist_path, distributed_graphs)
        print(f"Jaccard graph loaded in {(time.time() - subtic):.2f} seconds...")

    # Check if k-NN graph is cached (but Jaccard is not)
    elif os.path.exists(knn_edgelist_path):
        print(
            "Loading cached kNN edgelist for Jaccard graph "
            f"computation: {knn_edgelist_path}"
        )
        compute_and_cache_jac_edgelist(
            knn_edgelist_path, jac_edgelist_path, distributed_graphs
        )
        jac_graph = load_jac_graph(jac_edgelist_path, distributed_graphs)
        print(
            "Jaccard graph computed, cached, and reloaded in "
            f"{(time.time() - subtic):.2f} seconds..."
        )

    # Neither k-NN nor Jaccard graphs are cached - compute from scratch
    else:
        if distributed_knn:
            print("Starting distributed cluster for kNN computation...")

            # Configure Dask for RAPIDS 23.12 compatibility
            # Disable UCX (unified communication) to avoid compatibility issues
            os.environ["DASK_UCX__ENABLE"] = "False"
            os.environ["DASK_RMM__POOL_SIZE"] = "1GB"

            # Initialize local CUDA cluster with TCP protocol
            cluster = LocalCUDACluster(
                n_workers=2,  # Number of GPU workers
                threads_per_worker=1,  # One thread per GPU
                protocol="tcp",  # Use TCP instead of UCX for stability
                silence_logs=False,
                rmm_pool_size="1GB",  # RAPIDS Memory Manager pool size
                rmm_managed_memory=False,
                jit_unspill=False,
                local_directory="/tmp/dask-worker-space",
                death_timeout="600s",  # Worker timeout
            )
            client = Client(cluster, timeout="600s", heartbeat_interval="60s")

            try:
                # Note: Do NOT initialize Comms with p2p=True when using TCP
                compute_and_cache_knn_edgelist(
                    input_csv_path, knn_edgelist_path, features, n_neighbors, client
                )
            finally:
                # Always clean up cluster resources
                client.close()
                cluster.close()
        else:
            print("Using single GPU for kNN computation...")
            compute_and_cache_knn_edgelist(
                input_csv_path, knn_edgelist_path, features, n_neighbors, None
            )

        print(
            f"{n_neighbors}NN edgelist computed and cached in "
            f"{(time.time() - subtic):.2f} seconds..."
        )

        subtic = time.time()

        # Compute Jaccard similarity on the k-NN graph
        compute_and_cache_jac_edgelist(
            knn_edgelist_path, jac_edgelist_path, distributed_graphs
        )
        jac_graph = load_jac_graph(jac_edgelist_path, distributed_graphs)
        print(
            "Jaccard graph computed, cached, and reloaded in "
            f"{(time.time() - subtic):.2f} seconds..."
        )

    subtic = time.time()

    # Run Leiden community detection algorithm
    print("Computing Leiden clustering over Jaccard graph...")
    clusters, modularity = cugraph.leiden(jac_graph)
    print(f"Leiden clustering completed in {(time.time() - subtic):.2f} seconds...")
    print(f"Clusters detected: {len(clusters.partition.unique())}")
    print(f"Clusters modularity: {modularity}")

    # Sort cluster assignments by vertex ID and extract partition values
    clusters = clusters.sort_values(by="vertex").partition.values

    # Relabel clusters by size and filter small clusters
    clusters = sort_by_size(clusters, min_size)

    # Save results to Parquet file
    out_parquet_path = input_csv_path.rsplit(".", 1)[0]
    out_parquet_path = f"{out_parquet_path}_{n_neighbors}NN_leiden.parquet"
    print(f"Writing output dataframe: {out_parquet_path}")

    # Load original data and add cluster assignments
    df = cudf.read_csv(input_csv_path)
    df["cluster"] = clusters
    df.to_parquet(out_parquet_path)

    # Reload from Parquet to ensure consistency
    df = cudf.read_parquet(out_parquet_path)
    print(f"Grapheno completed in {(time.time() - tic):.2f} seconds!")

    return df


################################################
# IMPLEMENTATION NOTES
################################################
#
# Current Limitations (as of RAPIDS 23.12):
# - Jaccard similarity: Single GPU only
# - Leiden clustering: Single GPU only
#
# Future Improvements:
# When RAPIDS adds distributed implementations, update:
# - cugraph.jaccard -> cugraph.dask.jaccard
# - cugraph.leiden -> cugraph.dask.leiden
# - Set distributed_graphs=True by default
#
# Alternative for Memory Issues:
# - Use cugraph.dask.louvain for distributed clustering
#   if Leiden exceeds single GPU memory
#
################################################
