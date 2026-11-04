# Gender Polarization and Hate Speech

This repository contains research code, coding protocols, and aggregate results for a study of negative emotions in Chinese gender-issue short videos and incivility in their comment sections. The study examines Douyin videos using the Emotions as Social Information framework.

The manuscript text and its source files are not included in this public repository. The figures and tables here follow the analysis specification used by the current anonymous manuscript. They should be read as associations within the study sample, not as causal effects or platform-wide prevalence estimates.

## Research Focus

1. How are anger, disgust, fear, and sadness in short videos associated with incivility in first-level comments?
2. Does video content context moderate these associations?
3. How do the targets of incivil comments vary by content context, and do emotion associations with hostility toward women and men vary by a video's main narrative object?

## Data

The study used keyword-based discovery of Douyin gender-issue videos. After relevance screening and deduplication, the source pool contained 5,421 videos. A study sample of 400 videos was selected for video coding and comment analysis. The aggregate tables describe 395,234 determinate first-level comments, of which 19,738 were coded as incivil.

The public repository contains [coding protocols](data/annotations/), [aggregate figure data](results/figure_data/), [tables](results/tables/), and [figures](results/figures/). Raw videos, comments, platform identifiers, row-level annotations, browser profiles, and credentials are not published. See the [data notes](data/README.md) for the boundary between public and restricted materials.

## Method

Video-level coding records four discrete negative emotions on a 0–3 scale, content context, narrative object, and gender-group generalization. Comment-level coding distinguishes incivility from hostility directed at women or men; the latter identifies the **target** of a comment, not the commenter's gender. The [video](data/annotations/video_codebook_v1_2.md) and [comment](data/annotations/comment_codebook_v1_0.md) codebooks define these categories.

The manuscript analysis uses grouped binomial models with comment counts and video-cluster robust intervals, alongside descriptive target distributions and interaction tests. Figure 1 also shows observed comment-pooled rates; those descriptive rates should not be interpreted as adjusted model estimates. The [results guide](results/README.md) maps each public figure and table to its source data and plotting code.

## Repository Structure

```text
.
├── README.md
├── .gitignore
├── data/
│   ├── annotations/       # coding protocols, without row-level annotations
│   ├── raw/               # data availability note only
│   └── processed/         # restricted-data note only
├── scripts/
│   ├── crawler/           # Douyin collection package and example search config
│   ├── annotation/        # video-coding utility
│   └── analysis/hostility/ # model, aggregate export, and R plotting scripts
├── results/
│   ├── figure_data/       # aggregate CSVs for manuscript figures
│   ├── figures/           # manuscript figures 1–4
│   └── tables/            # aggregate Table 1 and Table 2 materials
├── docs/
│   └── research_design/   # study design and interpretation notes
└── tests/                 # data-free model-unit tests
```

## Reuse and Limits

The scripts preserve the study's collection and analysis logic. Re-estimating models requires the restricted local research data described in [scripts/README.md](scripts/README.md); the published aggregate CSVs can be used to inspect and redraw the figures without those data. Automated video and comment labels and the keyword-discovered sample limit generalization. The repository is a research snapshot and may be updated as validation and manuscript revision proceed.
