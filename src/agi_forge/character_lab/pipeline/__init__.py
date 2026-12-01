"""Character pipeline (NPC-01C): build specification, stages with explicit inputs and outputs, content-addressed
incremental cache, quality profiles and the `agi-forge character build/plan` commands.

This package file imports nothing on purpose: stage fingerprints hash the source files a stage can execute, found
by following imports, and an import here would tie every stage to every module of the pipeline.
"""
