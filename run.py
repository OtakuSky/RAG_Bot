"""
Entrypoint for the Multi-Agent RAG Legal Contract console application.
Adds RAG_BOT root to sys.path so config and src.llm_handler are available.
"""

import sys
import os

# Ensure RAG_BOT root is on path for config and src.llm_handler
RAG_BOT_DIR = os.path.dirname(os.path.abspath(__file__))
if RAG_BOT_DIR not in sys.path:
    sys.path.insert(0, RAG_BOT_DIR)

from src.orchestrator import run_pipeline
from src.console import run_repl

if __name__ == "__main__":
    run_repl(run_pipeline)
