from importlib.metadata import version
from time import gmtime, strftime

from rapids_phenograph.cluster import cluster

__version__ = version("rapids_phenograph")
print(f"(Running RAPIDS_PhenoGraph {__version__})")
print(strftime("%Y-%m-%d %H:%M:%S", gmtime()))
