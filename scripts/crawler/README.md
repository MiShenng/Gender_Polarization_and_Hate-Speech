# Collection code

The `gender_collector` package records keyword discovery, relevance screening, sampling, first-level comment collection, and audit steps. `config.four_topics_60.toml` contains 60 primary terms across four topic groups plus 20 supplementary discovery terms. Search terms document discovery routes; they are not video topic labels.

From the repository root, after installing the collection dependencies and setting up a private browser profile outside this repository, the command entry point is:

```sh
PYTHONPATH=scripts/crawler python3 -m gender_collector --help
```

The example configuration resolves `project_root` to the repository root and `data_root` to the ignored `data/` directory. Collection state, browser profiles, and raw outputs must stay local. Do not run a collection job merely to verify this published snapshot; the included package and sample config document the method.
