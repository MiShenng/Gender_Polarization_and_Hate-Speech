# Aggregate results

These files correspond to the analysis specification and figure choices in the current anonymous manuscript. No manuscript text or row-level platform data are included. For the overall anger association, the manuscript model reports **OR = 1.59**; a different comment-weighted specification is not presented here as the manuscript result.

The [analysis summary](analysis_summary.md) gives the principal descriptive and model results with links to the supporting aggregate files.

## Manuscript figures

| Figure | Public file | What it displays |
| --- | --- | --- |
| 1 | [Emotion gradients](figures/figure1_pooled_emotion_gradients.pdf) | Observed comment-pooled incivility rates by emotion intensity; descriptive, not adjusted model estimates. |
| 2 | [Context moderation](figures/figure2_rq2_context_moderation_weighted.pdf) | Adjusted incivility by sadness intensity and content context. |
| 3 | [Attack targets and generalization](figures/figure3_rq3a_targets_and_generalization_weighted.pdf) | Target composition and gender-group generalization. |
| 4 | [Narrative object and targets](figures/figure4_rq3b_narrative_targets_weighted.pdf) | Emotion associations with hostility toward women and men by narrative object. |

## Tables and source data

- [Table 1 PDF](tables/table1_integrated_sample_onepage.pdf), [Table 1 TeX](tables/table1_sample_descriptives.tex), and [aggregate Table 1 CSV](figure_data/table1_sample_descriptives.csv): sample characteristics and coded comment outcomes.
- [Table 2 TeX](tables/table2_rq2_context_moderation.tex): context-specific adjusted odds ratios and interaction tests.
- [`figure_data/`](figure_data/): aggregate CSVs used to plot and audit the manuscript figures. Files contain model coefficients, intervals, group counts, or percentages; they contain no comment text or video identifiers.

The main analytic universe has 400 sampled videos, 395,234 determinate first-level comments, and 19,738 comments coded as incivil. Model-specific samples can be smaller because some video variables are indeterminate. See the [study design notes](../docs/research_design/README.md) and [analysis scripts](../scripts/README.md) for interpretation and input requirements.
