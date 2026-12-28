"""Tracing: an in-memory record per request, exported once it is complete.

The pipeline imports `trace` and `exporter`; only `langfuse_exporter` knows the
SDK exists. See trace.py for why nothing calls the SDK inline.
"""
