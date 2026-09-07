# Public source distribution

This export uses a positive source allowlist, not a copy of a remote home directory. It includes root Python modules, run launchers, anchors and v3_gold modules, and the vendored OpenEvolve engine/build metadata.

Excluded: artifacts, data, model weights, caches, environment directories, .ssh, .git, private live configuration, historical experiment reports and numbered personal shell snippets. Credentials are supplied through environment-variable names; example/test placeholders are not live credentials.

Portability changes in this export include removing the private enclosing monorepo import prefix, replacing personal model-path defaults, and skipping a dataset-dependent regression test when its external data is absent. All other framework changes should be reviewed as ordinary source before publication.

No remote was configured and no GitHub push was performed. The export contains no prior commit history. Secret pattern scanning is a release check, not a guarantee against every possible credential format.
