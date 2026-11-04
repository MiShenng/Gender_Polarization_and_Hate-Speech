# Research scripts

The source tree keeps the collection package and analytic modules in separate directories while preserving their Python import names.

- [`crawler/gender_collector/`](crawler/gender_collector/): Douyin discovery, sampling, collection, normalization, and audit code. The [example config](crawler/config.four_topics_60.toml) records the four-topic keyword design and writes local data under the repository's ignored `data/` path.
- [`annotation/video_coding1.py`](annotation/video_coding1.py): video-level coding utility. Coding decisions are defined in the [video codebook](../data/annotations/video_codebook_v1_2.md).
- [`analysis/hostility/`](analysis/hostility/): model code, aggregate exports, and R table/figure scripts for the manuscript analysis.

Re-estimation requires private row-level inputs. The analysis code expects a local video-coding directory, video metadata CSV, cleaned-comment SQLite database, and coded-comment CSV in its documented source paths. These files are intentionally absent from the public repository. Python dependencies are listed in [`analysis/requirements.txt`](analysis/requirements.txt) and [`crawler/requirements.txt`](crawler/requirements.txt). Credentials, if needed for collection, must be supplied outside the repository.

The video-coding utility defaults to the public v1.2 codebook but requires an explicit local `--config` path; its configuration and API credentials are not published. Its media and metadata inputs are also restricted.

The published aggregate CSVs can be passed directly to the R figure and table scripts. From the repository root, with `ggplot2`, `patchwork`, and `ragg` installed:

```sh
Rscript scripts/analysis/hostility/plot_ica2027_paper_weighted.R results/figure_data output/figures
Rscript scripts/analysis/hostility/table_ica2027_paper_sample.R results/figure_data output/tables
Rscript scripts/analysis/hostility/table_ica2027_sample_onepage.R results/figure_data output/tables
```

The manuscript's Figure 1 is the separately archived descriptive graphic in [`results/figures/`](../results/figures/). The plotting script also creates a presentation of the same aggregate emotion data. The commands above write into ignored `output/` directories so the published figures remain unchanged.

With the analysis Python dependencies installed, data-free unit checks for the weighted model utilities can be run with:

```sh
PYTHONPATH=scripts/analysis python3 -m unittest discover -s tests -p 'test_ica2027_weighted_only.py'
python3 -m unittest discover -s tests -p 'test_video_coding_cli.py'
```
