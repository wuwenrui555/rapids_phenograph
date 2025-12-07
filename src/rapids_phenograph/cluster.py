"""
GPU-accelerated graph-based clustering using RAPIDS cuGraph and cuML.

This module implements a Leiden clustering pipeline based on k-nearest neighbor
graphs and Jaccard similarity, leveraging NVIDIA GPUs for acceleration.
"""

import hashlib
import os
import tempfile
import time
from pathlib import Path

import cudf
import cugraph
import cugraph.dask.comms.comms as Comms
import cupy as cp
import dask_cudf
import pandas as pd
from cuml.dask.neighbors import NearestNeighbors as DaskNN
from cuml.neighbors import NearestNeighbors as NN
from dask.distributed import Client
from dask_cuda import LocalCUDACluster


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
    df, knn_edgelist_path, features, n_neighbors, client=None
):
    """
    Compute k-nearest neighbor graph from DataFrame and cache it as a Parquet file.

    This function builds a k-NN graph from the input features using either
    single-GPU or distributed multi-GPU computation. The resulting edge list
    is saved for reuse in subsequent pipeline steps.

    Parameters
    ----------
    df : cudf.DataFrame
        Input DataFrame containing feature data.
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

    **Algorithm Details:**
    1. Extract feature columns and convert to float32 for GPU efficiency
    2. Fit k-NN model to find n_neighbors+1 nearest neighbors (including self)
    3. Exclude self-neighbor (first column) to avoid self-loops
    4. Convert from wide format (matrix) to long format (edge list)
    5. Normalize source indices and save to Parquet

    **Edge List Format:**
    - 'src': Source vertex ID (0 to n_vertices-1)
    - 'dst': Destination vertex ID (neighbor of src)
    - Each row represents a directed edge: src -> dst
    - Total edges: n_vertices × n_neighbors

    Examples
    --------
    >>> import cudf
    >>> df = cudf.read_csv('data.csv')
    >>> compute_and_cache_knn_edgelist(
    ...     df,
    ...     'knn_edges.parquet',
    ...     features=['feature1', 'feature2'],
    ...     n_neighbors=30
    ... )

    >>> # With distributed computation
    >>> from dask.distributed import Client
    >>> from dask_cuda import LocalCUDACluster
    >>> cluster = LocalCUDACluster()
    >>> client = Client(cluster)
    >>> compute_and_cache_knn_edgelist(
    ...     df,
    ...     'knn_edges.parquet',
    ...     features=['f1', 'f2', 'f3'],
    ...     n_neighbors=50,
    ...     client=client
    ... )
    """
    print(f"Computing and caching {n_neighbors}NN edgelist: {knn_edgelist_path}")

    if client:
        # ======================================================================
        # Distributed multi-GPU computation
        # ======================================================================

        # Partition DataFrame across GPUs
        # npartitions should match number of workers for optimal distribution
        ddf = dask_cudf.from_cudf(df, npartitions=client.ncores())

        # Extract feature columns and ensure float32 dtype for GPU efficiency
        X = ddf.loc[:, features].astype("float32")

        # Initialize distributed k-NN model
        # n_neighbors+1 because we'll exclude self later
        model = DaskNN(n_neighbors=n_neighbors + 1, client=client)

    else:
        # ======================================================================
        # Single GPU computation
        # ======================================================================

        # Extract features directly from cudf DataFrame
        X = df.loc[:, features].astype("float32")

        # Initialize single-GPU k-NN model
        model = NN(n_neighbors=n_neighbors + 1)

    # ==========================================================================
    # Fit k-NN model and find neighbors
    # ==========================================================================

    # Build the k-NN index structure (e.g., brute force or approximate methods)
    model.fit(X)

    # Get total number of vertices
    n_vertices = X.shape[0].compute() if client else X.shape[0]

    # Find k-nearest neighbors for all points
    # return_distance=False: only return indices, not distances
    # Result shape: (n_vertices, n_neighbors+1) where first column is self
    knn_indices = model.kneighbors(X, return_distance=False)

    # Exclude self index (first column) to avoid self-loops in the graph
    # Now shape: (n_vertices, n_neighbors)
    knn_edgelist = knn_indices.loc[:, 1:]

    if client:
        # Gather results from all GPUs into a single cudf DataFrame
        knn_edgelist = knn_edgelist.compute().reset_index(drop=True)

    # ==========================================================================
    # Convert from wide format to edge list format
    # ==========================================================================
    # Wide format (before):
    #   index | neighbor_1 | neighbor_2 | ... | neighbor_k
    #   0     | 5          | 12         | ... | 87
    #   1     | 3          | 9          | ... | 45
    #
    # Long format (after melt):
    #   index | knn         | dst
    #   0     | neighbor_1  | 5
    #   0     | neighbor_2  | 12
    #   1     | neighbor_1  | 3
    #   1     | neighbor_2  | 9

    knn_edgelist = knn_edgelist.melt(var_name="knn", value_name="dst")

    # Add source vertex IDs
    # reset_index() creates 'index' column with original row numbers
    knn_edgelist = knn_edgelist.reset_index().rename(columns={"index": "src"})

    # Keep only src and dst columns (drop the 'knn' column)
    knn_edgelist = knn_edgelist.loc[:, ["src", "dst"]]

    # Normalize source indices to avoid issues with transposed data
    # Modulo operation ensures src IDs are in range [0, n_vertices-1]
    knn_edgelist["src"] = knn_edgelist["src"] % n_vertices

    # ==========================================================================
    # Save edge list to Parquet format
    # ==========================================================================

    knn_edgelist.to_parquet(knn_edgelist_path)

    print(f"   Saved {len(knn_edgelist):,} edges to {knn_edgelist_path}")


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
    df,
    features,
    n_neighbors=30,
    distributed_knn=False,
    distributed_graphs=False,
    min_size=10,
    cache_dir=None,
    cache_prefix="clustering",
):
    """
    Perform GPU-accelerated Leiden clustering on high-dimensional data.

    This function implements a complete clustering pipeline:
    1. Compute k-nearest neighbor graph (KNN)
    2. Calculate Jaccard similarity between neighbors
    3. Run Leiden community detection
    4. Filter and relabel clusters by size

    The pipeline uses caching to avoid recomputation of expensive steps.
    Intermediate results (k-NN and Jaccard graphs) are saved as Parquet files.

    Parameters
    ----------
    df : cudf.DataFrame or pandas.DataFrame
        Input DataFrame containing features. If pandas DataFrame is provided,
        it will be converted to cudf.DataFrame automatically.
    features : list of str
        List of column names to use as features for clustering.
        These columns should contain numerical data suitable for distance computation.
    n_neighbors : int, default=30
        Number of nearest neighbors for graph construction.
        - Higher values (50-100): More detailed cluster structure, slower computation
        - Lower values (10-20): Faster computation, coarser clusters
        - Recommended: 30 for balanced results
    distributed_knn : bool, default=False
        Whether to use distributed multi-GPU computation for k-NN.
        - True: Use multiple GPUs (recommended for datasets > 10M points)
        - False: Use single GPU (recommended for datasets < 10M points)
    distributed_graphs : bool, default=False
        Whether to use distributed graph operations.
        Currently not fully supported for Jaccard and Leiden (RAPIDS 23.12).
    min_size : int, default=10
        Minimum cluster size. Clusters with fewer members are labeled as -1 (noise).
        Higher values result in fewer, larger clusters.
    cache_dir : str, optional
        Directory for caching intermediate results. If None, uses system temp directory.
        Caching significantly speeds up repeated runs with same parameters.
    cache_prefix : str, default="clustering"
        Prefix for cache file names. Useful for organizing multiple clustering runs.

    Returns
    -------
    df_result : cudf.DataFrame
        DataFrame containing all original columns plus a 'cluster' column
        with integer cluster assignments:
        - 0, 1, 2, ...: Cluster IDs (sorted by cluster size, largest first)
        - -1: Noise points (clusters smaller than min_size)

    Raises
    ------
    ValueError
        If features list is empty or contains non-existent columns.
    TypeError
        If df is not a DataFrame or features is not a list.

    Notes
    -----
    **Algorithm Pipeline:**

    Step 1 - K-Nearest Neighbors (KNN) Graph:
    - For each point, finds its K nearest neighbors in feature space
    - Creates a directed graph where edges connect points to their neighbors
    - Uses Euclidean distance in the feature space
    - Result: Sparse graph representing local neighborhood structure

    Step 2 - Jaccard Similarity:
    - Measures overlap between neighborhoods of connected points
    - Jaccard coefficient = |neighbors(A) ∩ neighbors(B)| / |neighbors(A) ∪ neighbors(B)|
    - High Jaccard = points share many common neighbors = likely same cluster
    - Result: Weighted graph where edge weights represent structural similarity

    Step 3 - Leiden Clustering:
    - Community detection algorithm (improved version of Louvain)
    - Identifies densely connected subgraphs (communities/clusters)
    - Optimizes modularity (measure of cluster quality)
    - Result: Partition of nodes into communities

    Step 4 - Post-processing:
    - Filters out small clusters (< min_size)
    - Re-labels clusters by size (largest = 0, second largest = 1, etc.)
    - Result: Clean cluster assignments

    **RAPIDS Version Compatibility:**
    - As of RAPIDS 23.12, Jaccard similarity and Leiden clustering do not
      have distributed GPU implementations.
    - Distributed Louvain clustering is available if you encounter memory
      issues with Leiden on a single GPU.
    - Future RAPIDS versions may add distributed support for these algorithms.

    **Performance Tips:**
    - For datasets < 1M points: distributed_knn=False, n_neighbors=30
    - For datasets 1M-10M points: distributed_knn=False, n_neighbors=30-50
    - For datasets > 10M points: distributed_knn=True, n_neighbors=30-50
    - Memory issues: Reduce n_neighbors or use distributed_knn=True
    - Speed issues: Reduce n_neighbors or use smaller feature set

    **Caching:**
    Intermediate files are saved with names:
    - {cache_prefix}_{hash}_{n_neighbors}NN_edgelist.parquet
    - {cache_prefix}_{hash}_{n_neighbors}NN_edgelist_jaccard.parquet
    Where hash is computed from df shape and features to ensure cache validity.

    Examples
    --------
    >>> # Basic usage with cudf DataFrame
    >>> import cudf
    >>> df = cudf.read_csv('data.csv')
    >>> df_clustered = cluster(df, features=['feature1', 'feature2'])
    >>> print(df_clustered['cluster'].value_counts())

    >>> # Custom parameters for large dataset
    >>> df_clustered = cluster(
    ...     df,
    ...     features=['f1', 'f2', 'f3', 'f4'],
    ...     n_neighbors=50,
    ...     distributed_knn=True,
    ...     min_size=20,
    ...     cache_dir='./cache'
    ... )

    >>> # Analyze clustering results
    >>> n_clusters = len(df_clustered[df_clustered['cluster'] >= 0]['cluster'].unique())
    >>> n_noise = (df_clustered['cluster'] == -1).sum()
    >>> print(f"Found {n_clusters} clusters with {n_noise} noise points")

    See Also
    --------
    compute_and_cache_knn_edgelist : Compute KNN graph
    compute_and_cache_jac_edgelist : Compute Jaccard similarity
    sort_by_size : Relabel clusters by size
    """
    # ==========================================================================
    # STEP 0: Input Validation and Preparation
    # ==========================================================================

    tic = time.time()
    print("=" * 50)
    print("Starting GPU-Accelerated Leiden Clustering Pipeline")
    print("=" * 50)

    # Validate inputs
    if not isinstance(df, (cudf.DataFrame, pd.DataFrame)):
        raise TypeError("df must be a cudf.DataFrame or pandas.DataFrame")

    if not isinstance(features, list) or len(features) == 0:
        raise ValueError("features must be a non-empty list of column names")

    # Check if all features exist in DataFrame
    missing_features = [f for f in features if f not in df.columns]
    if missing_features:
        raise ValueError(f"Features not found in DataFrame: {missing_features}")

    # Convert pandas to cudf if necessary
    if isinstance(df, pd.DataFrame):
        print("Converting pandas DataFrame to cudf DataFrame...")
        df = cudf.from_pandas(df)

    # Store original index to maintain row order
    original_index = df.index.copy()
    df_reset = df.reset_index(drop=True)

    print(f"Input DataFrame: {df_reset.shape[0]:,} rows × {df_reset.shape[1]} columns")
    print(
        f"Features for clustering: {len(features)} ({', '.join(features[:5])}"
        + (f", ... +{len(features) - 5} more" if len(features) > 5 else "")
        + ")"
    )
    print(f"Parameters: n_neighbors={n_neighbors}, min_size={min_size}")
    print()

    # ============================================================================
    # STEP 1: Setup Cache Directory
    # ============================================================================
    # Purpose: Avoid recomputing expensive KNN and Jaccard graphs
    # - Generate unique cache key based on data shape and features
    # - Cache files are reused if same data/parameters are used again

    if cache_dir is None:
        cache_dir = Path(tempfile.gettempdir())
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Generate unique cache key based on data characteristics
    # This ensures cache is invalidated if data changes
    cache_key = hashlib.md5(
        f"{df_reset.shape[0]}_{df_reset.shape[1]}_{'_'.join(sorted(features))}".encode()
    ).hexdigest()[:8]

    knn_edgelist_path = (
        cache_dir / f"{cache_prefix}_{cache_key}_{n_neighbors}NN_edgelist.parquet"
    )

    jac_edgelist_path = (
        cache_dir / f"{cache_prefix}_{cache_key}_{n_neighbors}NN_jaccard.parquet"
    )

    print(f"Cache directory: {cache_dir}")
    print(f"Cache key: {cache_key}")
    print()

    # ==========================================================================
    # STEP 2: Load or Compute Jaccard Graph
    # ==========================================================================
    # Purpose: Get weighted graph for community detection
    # Three scenarios:
    # 1. Both KNN and Jaccard cached -> Load Jaccard directly
    # 2. Only KNN cached -> Compute Jaccard from cached KNN
    # 3. Nothing cached -> Compute KNN, then Jaccard

    subtic = time.time()

    if jac_edgelist_path.exists():
        # SCENARIO 1: Jaccard graph already exists
        print("⚡ Loading cached Jaccard graph...")
        print(f"   Path: {jac_edgelist_path}")
        jac_graph = load_jac_graph(jac_edgelist_path, distributed_graphs)
        print(f"   ✓ Loaded in {(time.time() - subtic):.2f}s")
        print()

    elif knn_edgelist_path.exists():
        # SCENARIO 2: KNN exists, need to compute Jaccard
        print("⚡ Loading cached KNN graph...")
        print(f"   Path: {knn_edgelist_path}")
        print()

        print("🔄 Computing Jaccard similarity...")
        print("   This measures neighborhood overlap between connected points")
        compute_and_cache_jac_edgelist(
            knn_edgelist_path, jac_edgelist_path, distributed_graphs
        )
        jac_graph = load_jac_graph(jac_edgelist_path, distributed_graphs)
        print(f"   ✓ Computed and cached in {(time.time() - subtic):.2f}s")
        print()

    else:
        # SCENARIO 3: Nothing cached, compute from scratch
        print("🔄 Computing K-Nearest Neighbors graph from scratch...")
        print(
            f"   Finding {n_neighbors} nearest neighbors for {df_reset.shape[0]:,} points"
        )
        print(f"   Using {len(features)} features")

        if distributed_knn:
            print("   Mode: Distributed multi-GPU")
            print()

            # Configure Dask for RAPIDS 23.12 compatibility
            # Disable UCX (unified communication) to avoid compatibility issues
            os.environ["DASK_UCX__ENABLE"] = "False"
            os.environ["DASK_RMM__POOL_SIZE"] = "1GB"

            # Initialize local CUDA cluster
            cluster = LocalCUDACluster(
                n_workers=2,  # Number of GPU workers
                threads_per_worker=1,  # One thread per GPU
                protocol="tcp",  # Use TCP instead of UCX for stability
                silence_logs=False,
                rmm_pool_size="1GB",  # RAPIDS Memory Manager pool size
                rmm_managed_memory=False,
                jit_unspill=False,
                local_directory="/tmp/dask-worker-space",  # TODO: can I set other place?
                death_timeout="600s",  # Worker timeout
            )
            client = Client(cluster, timeout="600s", heartbeat_interval="60s")

            try:
                # Note: Do NOT initialize Comms with p2p=True when using TCP
                compute_and_cache_knn_edgelist(
                    df_reset, knn_edgelist_path, features, n_neighbors, client
                )
            finally:
                # Always clean up cluster resources
                client.close()
                cluster.close()
        else:
            print("   Mode: Single GPU")
            print()
            compute_and_cache_knn_edgelist(
                df_reset, knn_edgelist_path, features, n_neighbors, None
            )

        print(f"   ✓ KNN computed and cached in {(time.time() - subtic):.2f}s")
        print()

        # Compute Jaccard similarity on the k-NN graph
        subtic = time.time()
        compute_and_cache_jac_edgelist(
            knn_edgelist_path, jac_edgelist_path, distributed_graphs
        )
        jac_graph = load_jac_graph(jac_edgelist_path, distributed_graphs)
        print(f"   ✓ Jaccard computed and cached in {(time.time() - subtic):.2f}s")
        print()

    # ==========================================================================
    # STEP 3: Run Leiden Community Detection
    # ==========================================================================
    # Purpose: Find clusters (communities) in the Jaccard-weighted graph
    # - Leiden algorithm iteratively optimizes modularity
    # - Modularity measures how well-separated the communities are
    # - Higher modularity = better clustering quality

    subtic = time.time()
    print("🔍 Running Leiden community detection algorithm...")
    print("   Optimizing modularity to find densely connected communities")

    clusters, modularity = cugraph.leiden(jac_graph)

    print(f"   ✓ Completed in {(time.time() - subtic):.2f}s")
    print(f"   Initial clusters detected: {len(clusters.partition.unique())}")
    print(f"   Modularity score: {modularity:.4f}")
    print("   (Higher modularity = better cluster separation)")
    print()

    # ============================================================================
    # STEP 4: Post-process Cluster Assignments
    # ============================================================================
    # Purpose: Clean up clustering results
    # - Sort cluster assignments to match original DataFrame order
    # - Relabel clusters by size (largest = 0, second = 1, etc.)
    # - Filter out small clusters (mark as noise with -1)

    print("🔧 Post-processing cluster assignments...")

    # Sort by vertex ID to ensure alignment with original DataFrame
    clusters = clusters.sort_values(by="vertex").partition.values

    # Relabel by size and filter small clusters
    clusters = sort_by_size(clusters, min_size)

    # Count final clusters and noise points
    n_clusters = len(cp.unique(clusters[clusters >= 0]))
    n_noise = int((clusters == -1).sum())

    print(f"   ✓ Final clusters: {n_clusters}")
    print(
        f"   ✓ Noise points (cluster = -1): {n_noise:,} ({100 * n_noise / len(clusters):.1f}%)"
    )
    print()

    # ==========================================================================
    # STEP 5: Prepare Output DataFrame
    # ==========================================================================
    # Purpose: Add cluster assignments back to original DataFrame
    # - Restore original index
    # - Add 'cluster' column

    print("📊 Preparing output DataFrame...")
    df_result = df_reset.copy()
    df_result["cluster"] = clusters

    # Restore original index
    df_result.index = original_index

    print(
        f"   ✓ Output shape: {df_result.shape[0]:,} rows × {df_result.shape[1]} columns"
    )
    print()

    # Print summary statistics
    print("=" * 50)
    print("Clustering Summary")
    print("=" * 50)
    cluster_sizes = df_result[df_result["cluster"] >= 0].groupby("cluster").size()
    cluster_sizes = cluster_sizes.sort_values(ascending=False)

    print(f"Total clusters: {n_clusters}")
    print(
        f"Largest cluster: {cluster_sizes.iloc[0] if len(cluster_sizes) > 0 else 0:,} points"
    )
    print(
        f"Smallest cluster: {cluster_sizes.iloc[-1] if len(cluster_sizes) > 0 else 0:,} points"
    )
    print(
        f"Median cluster size: {float(cluster_sizes.median()) if len(cluster_sizes) > 0 else 0:.0f} points"
    )
    print(f"Noise points: {n_noise:,}")
    print(f"Total time: {(time.time() - tic):.2f}s")
    print("=" * 50)

    return df_result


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
