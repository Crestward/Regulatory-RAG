"""regrag — a regulatory-RAG assistant over the FCA Handbook.

Public surface:

    from regrag import RagPipeline, load_pipeline

`load_pipeline()` builds (or loads a prebuilt) index and returns a ready
pipeline. See `regrag.pipeline` for details.
"""

from regrag.config import Config
from regrag.pipeline import RagPipeline, Answer, load_pipeline

__all__ = ["Config", "RagPipeline", "Answer", "load_pipeline"]
__version__ = "0.1.0"
