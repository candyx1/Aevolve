# Public source distribution

This distribution contains the current REGENERATE/R6.2 workflow, its shared runtime dependencies and regression tests, anchors, and the locally adapted OpenEvolve engine. EvalTree source is included in the sibling directory.

Retained launchers cover anchor construction, live input preparation, R6.2 anchored/Pro generation, first and sequential optimizer mutations, target/relation replay, and static KBU/gradient evaluation. Superseded V1, V3/V4 and R5 experiment launchers, old standalone training drivers and their retired entry-point tests are removed. Shared earlier-version modules remain to preserve current imports and public package APIs.

Excluded: experiment outputs, dataset contents, model weights, API responses, caches, environment directories, private configuration and Git history. Credentials are provided through environment variables.

Portability changes include standalone package imports, removal of personal path defaults, and skipping a regression check when its separately supplied dataset is absent. Linux GPU/model experiments must be run in the intended remote environment.
