# Discrete Negative Emotions and Gender Directed Incivility in Short Videos

> **From Emotion to Hostility: Discrete Negative Emotions and Gender-Directed Incivility in Chinese Gender-Issue Short Videos**
>
> This paper is currently a long abstract undergoing review by ICA, so it hasn't been published yet. I don't think it will be accepted, so I plan to write it after I finish my current workload : (

## Study Overview

Drawing on the Emotions as Social Information (EASI) model, this study examines how discrete negative emotions in Chinese gender issue short videos on Douyin relate to uncivil expression and gender directed hostility in comment sections. From 5,421 screened videos, we analyze 400 videos and 395,234 determinate first level comments to address four research questions:

- **RQ1:** What associations exist between the four discrete emotions of anger, disgust, fear, and sadness in short videos and the level of uncivil expression in their comment sections?
- **RQ2:** Do different content contexts moderate the relationship between negative discrete emotions and uncivil expression in comment sections?
- **RQ3a:** How are uncivil comments directed at the two gender groups distributed across different content contexts?
- **RQ3b:** Does the association between video emotion and the proportions of hostility directed at women and at men vary with the video's primary narrative object?

## Main Results

- **Sample:** Across 400 videos and 395,234 determinate first level comments, 19,738 comments (4.99%) were incivil, including 3,867 with hostility toward women (0.98%) and 2,127 with hostility toward men (0.54%).
- **RQ1:** Controlling for other emotions and video level characteristics, **anger** showed the strongest positive association with incivility (OR = 1.59, *p* < .001), **sadness** was marginal (OR = 1.28, *p* = .053), **disgust** was not significant (OR = 1.11, *p* = .365), and **fear** showed a negative association (OR = 0.75, *p* = .017).
- **RQ2:** Content context significantly moderated **sadness**, χ²(3) = 15.61, *p* = .0014, with its positive association appearing mainly in *violence and safety* videos (OR = 1.43); anger and disgust did not show significant context interactions.
- **RQ3a:** Attack targets differed significantly across content contexts, χ²(12) = 1,416.83, *p* < .001: *marriage and family* and *gender norms and policy* videos more often directed attacks at gender groups, whereas *violence and safety* videos more often targeted specific individuals or behaviors. Stronger **gender group generalization** predicted higher gender targeted hostility (OR = 1.62, *p* < .001).
- **RQ3b:** The video's primary narrative object significantly moderated the associations of **anger**, χ²(3) = 11.78, *p* = .008, and **sadness**, χ²(3) = 13.37, *p* = .004, with overall gender hostility: negative emotions in *men's experience* narratives mainly translated into hostility toward women, in *gender relations* narratives mainly into hostility toward men, and in *institutions and society* narratives no longer turned into gender group hostility.


## Main Contributions

1. **Extends EASI to multimodal short video discourse.** Shows that discrete negative emotions carry divergent communicative associations and should be measured separately rather than collapsed into generic negativity.
2. **Links narrative framing to gendered hostility.** Demonstrates how content context, gender group generalization, and primary narrative objects channel uncivil expression toward either specific individuals/behaviors or opposing gender groups.
3. **Implications for curbing gender polarization.** Suggests reducing group level labeling and encouraging institutional attribution rather than simply suppressing emotional expression.

## Data

Only coding protocols and aggregate outputs are public:

- [`data/annotations/`](data/annotations/): video and comment coding protocols (no coded rows).
- [`results/figure_data/`](results/figure_data/): 11 aggregate CSVs backing Figures 1 to 4 and Tables 1 and 2.
- [`results/figures/`](results/figures/) and [`results/tables/`](results/tables/): manuscript figures and summary tables.

## Reproduce the Figures and Tables

Run from the repository root in R to redraw Figures 1 to 4 and Table 1 from the public aggregate CSVs:

```bash
Rscript scripts/analysis/hostility/plot_ica2027_paper_weighted.R results/figure_data output/figures
Rscript scripts/analysis/hostility/table_ica2027_paper_sample.R results/figure_data output/tables
Rscript scripts/analysis/hostility/table_ica2027_sample_onepage.R results/figure_data output/tables
```

## Repository Structure

```text
.
├── data/
│   ├── annotations/          # video and comment coding protocols
│   ├── raw/                  # withheld raw data note
│   └── processed/            # withheld processed data note
├── scripts/
│   ├── crawler/              # Douyin collection package
│   ├── annotation/           # video level coding utility
│   └── analysis/hostility/   # models, aggregate exports, and R plotting scripts
├── results/
│   ├── analysis_summary.md   # summary of principal findings
│   ├── figure_data/          # aggregate CSVs for Figures 1 to 4 and Tables 1 and 2
│   ├── figures/              # manuscript Figures 1 to 4
│   └── tables/               # Table 1 and Table 2 materials
├── docs/research_design/     # design and interpretation notes
└── tests/                    # data free utility tests
```

## Data Ethics and Limitations

Raw videos, comment text, platform/user identifiers, row level labels, browser profiles, and credentials are withheld under research ethics and platform requirements. Keyword based sampling, automated coding, sparse subgroup cells, and high volume videos limit generalization. This repository is a research snapshot subject to revision.

## AI Use Disclosure

LLM were used alongside human codebooks for annotation. DeepL and generative AI tools (GPT/Codex) assisted with translation, language polishing, repository organization, and parts of the Python and R scripts.