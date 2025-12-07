from importlib.metadata import version
from time import gmtime, strftime

__version__ = version("rapids_phenograph")
print(f"(Running RAPIDS_PhenoGraph {__version__})")
print(strftime("%Y-%m-%d %H:%M:%S", gmtime()))
