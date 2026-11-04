#!/usr/bin/env Rscript
options(stringsAsFactors = FALSE)
suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
})

args <- commandArgs(trailingOnly = TRUE)
data_dir <- if (length(args) >= 1) args[[1]] else "output/paper_tables_and_figure_data"
figure_dir <- if (length(args) >= 2) args[[2]] else "output/figures_ica2027_weighted_final"
dir.create(figure_dir, recursive = TRUE, showWarnings = FALSE)
read_data <- function(name) read.csv(file.path(data_dir, name), fileEncoding = "UTF-8-BOM",
                                      check.names = FALSE)
save_figure <- function(plot, stem, width, height) {
  ggsave(file.path(figure_dir, paste0(stem, ".png")), plot = plot,
         device = ragg::agg_png, width = width, height = height,
         units = "in", dpi = 300, bg = "white")
  ggsave(file.path(figure_dir, paste0(stem, ".pdf")), plot = plot,
         device = cairo_pdf, family = "Times New Roman",
         width = width, height = height, units = "in", bg = "white")
}

ink <- "#222222"
dark <- "#4D4D4D"
middle <- "#808080"
light <- "#BDBDBD"
context_names <- c("Marriage & family", "Violence & safety",
                   "Work & social roles", "Gender norms & policy")
narrative_names <- c("Women", "Men", "Gender relations", "Institutions & society")
emotion_names <- c(anger = "Anger", disgust = "Disgust", fear = "Fear", sadness = "Sadness")
target_names <- c("Non-gendered", "Anti-women", "Anti-men", "Both genders")
theme_aejmc <- function(base_size = 11) {
  theme_classic(base_family = "Times New Roman", base_size = base_size) +
    theme(text = element_text(family = "Times New Roman", colour = ink),
          axis.line = element_line(colour = ink, linewidth = .45),
          axis.ticks = element_line(colour = ink, linewidth = .4),
          strip.background = element_blank(),
          strip.text = element_text(face = "bold", size = base_size),
          legend.position = "top", legend.key = element_blank(),
          panel.spacing = unit(.9, "lines"),
          plot.margin = margin(8, 12, 8, 8))
}

grad <- read_data("fig1a_rq1_emotion_intensity_means.csv")
main <- read_data("fig1b_rq1_controlled_logit_m3_overall.csv")
rq2 <- read_data("fig2_rq2_weighted_adjusted_context_or.csv")
rq2_test <- read_data("fig2_rq2_weighted_interaction_tests.csv")
rq2_predictions <- read_data("fig2_rq2_sadness_context_adjusted_predictions.csv")
matrix <- read_data("fig3_rq3a_context_target_matrix.csv")
generalization <- read_data("fig3_rq3a_gender_generalization_means.csv")
target_pathway <- read_data("fig1b_alt_rq1_target_pathway_logit.csv")
rq3 <- read_data("fig4_rq3b_weighted_matched_narrative_or.csv")
rq3_test <- read_data("fig4_rq3b_weighted_matched_interaction_tests.csv")
if (nrow(grad) != 16 || nrow(rq2) != 16 || nrow(rq2_test) != 4 ||
    nrow(rq2_predictions) != 64 || nrow(matrix) != 20 ||
    nrow(generalization) != 4 || nrow(rq3) != 48 || nrow(rq3_test) != 12 ||
    sum(matrix$n) != 19738 ||
    any(abs(aggregate(row_percent ~ content_context, matrix, sum)$row_percent - 1) > .001)) {
  stop("Figure data do not match the selected comment-weighted package")
}

# Figure 1: pooled descriptive rates, with the weighted M3 test in each facet strip.
m3 <- main[match(names(emotion_names), main$term), ]
if (anyNA(m3$OR)) stop("Missing weighted M3 emotion coefficients")
p_label <- function(x) ifelse(x < .001, "p<.001", sprintf("p=%.3f", x))
facet_labels <- setNames(sprintf("%s\nAdjusted OR %.2f, %s",
                                 unname(emotion_names), m3$OR, p_label(m3$p)),
                         names(emotion_names))
grad$facet_label <- factor(facet_labels[grad$emotion], levels = facet_labels)
grad$n_label <- paste0("n=", grad$n_videos)
p1 <- ggplot(grad, aes(score, pooled_incivil_pct)) +
  geom_line(colour = ink, linewidth = .7) +
  geom_point(shape = 21, fill = dark, colour = ink, size = 2.4, stroke = .35) +
  geom_text(aes(label = n_label), vjust = -1.05, family = "Times New Roman", size = 2.8) +
  facet_wrap(~facet_label, ncol = 2) +
  scale_x_continuous(breaks = 0:3) +
  scale_y_continuous(breaks = seq(0, 12, 3), limits = c(0, 13),
                     labels = function(x) sprintf("%.0f%%", x),
                     expand = expansion(mult = c(0, .02))) +
  labs(x = "Emotion intensity (0–3)", y = "Pooled incivility rate",
       caption = "Points/lines: observed comment-pooled rates. Facet labels: full-control M3, 398 videos; n counts videos at each score.") +
  theme_aejmc(10)
save_figure(p1, "figure1_rq1_emotions_weighted", 10.2, 6.0)

# Figure 2: adjusted predicted rates for the sadness-by-context interaction.
sadness <- rq2_predictions[rq2_predictions$emotion == "sadness", ]
if (nrow(sadness) != 16 || anyNA(sadness$adjusted_pred_pct))
  stop("Missing weighted sadness predictions")
sadness$context_en <- factor(context_names[sadness$content_context], levels = context_names)
p2 <- ggplot(sadness, aes(score, adjusted_pred_pct)) +
  geom_errorbar(aes(ymin = pred_ci95_low_pct, ymax = pred_ci95_high_pct),
                width = .12, colour = middle, linewidth = .55) +
  geom_line(colour = ink, linewidth = .7) +
  geom_point(data = subset(sadness, observed_n_videos >= 5),
             shape = 21, fill = dark, colour = ink, size = 2.5) +
  geom_point(data = subset(sadness, observed_n_videos < 5),
             shape = 21, fill = "white", colour = ink, size = 2.7, stroke = .7) +
  facet_wrap(~context_en, ncol = 2) +
  scale_x_continuous(breaks = 0:3) +
  scale_y_continuous(breaks = seq(0, 20, 5),
                     labels = function(x) sprintf("%.0f%%", x), limits = c(0, 21)) +
  labs(x = "Sadness intensity (0–3)", y = "Adjusted predicted incivility rate",
       caption = NULL) +
  theme_aejmc(11) +
  theme(panel.grid.major.y = element_line(colour = "#E5E5E5", linewidth = .3))
save_figure(p2, "figure2_rq2_context_moderation_weighted", 9.2, 5.4)

# Figure 3: classifiable attack-target categories; the chi-square test uses all five.
if (sum(matrix$n) != 19738) stop("Incivil-comment denominator changed")
matrix_display <- subset(matrix, target_label_en != "Undetermined")
if (sum(matrix_display$n) != 19100) stop("Classifiable-target denominator changed")
matrix_display$context_en <- factor(context_names[matrix_display$content_context],
                                    levels = rev(context_names))
matrix_display$target_en <- factor(matrix_display$target_label_en,
                                   levels = rev(target_names))
matrix_display$context_total_display <- ave(matrix_display$n,
                                             matrix_display$content_context, FUN = sum)
matrix_display$share <- 100 * matrix_display$n / matrix_display$context_total_display
p3 <- ggplot(matrix_display, aes(share, context_en, fill = target_en)) +
  geom_col(width = .62, colour = "white", linewidth = .4) +
  geom_text(aes(label = ifelse(share >= 7, sprintf("%.1f%%", share), "")),
            position = position_stack(vjust = .5),
            family = "Times New Roman", size = 3.0,
            colour = ifelse(matrix_display$target_en %in% c("Anti-women", "Anti-men"), "white", ink)) +
  scale_fill_manual(values = c("Non-gendered" = "#D1D1D1", "Anti-women" = ink,
                               "Anti-men" = "#666666", "Both genders" = "#A5A5A5"),
                    breaks = target_names, drop = FALSE) +
  scale_x_continuous(breaks = seq(0, 100, 25),
                     labels = function(x) sprintf("%.0f%%", x),
                     expand = expansion(mult = c(0, 0))) +
  coord_cartesian(xlim = c(0, 100)) +
  labs(x = "Share among classifiable incivil comments", y = NULL, fill = NULL, caption = NULL) +
  theme_aejmc(11) + theme(legend.position = "top", legend.text = element_text(size = 9))
save_figure(p3, "figure3_rq3a_target_composition_weighted", 9.2, 4.6)

# Figure 4: compact target-specific OR matrices by narrative object.
target_subset <- rq3[rq3$outcome %in% c("Anti-women hostility", "Anti-men hostility"), ]
target_subset$outcome_en <- factor(target_subset$outcome,
                                   levels = c("Anti-women hostility", "Anti-men hostility"),
                                   labels = c("Anti-women", "Anti-men"))
target_subset$emotion_en <- factor(emotion_names[target_subset$emotion],
                                   levels = unname(emotion_names))
target_subset$narrative_row <- 5 - target_subset$narrative_object
target_subset$log2_or <- log2(target_subset$OR)
target_subset$or_label <- sprintf("%.2f", target_subset$OR)
target_subset$text_white <- target_subset$log2_or > .55
p4 <- ggplot(target_subset, aes(emotion_en, narrative_row)) +
  geom_tile(aes(fill = log2_or), width = .94, height = .86,
            colour = "white", linewidth = .65) +
  geom_text(aes(label = or_label, colour = text_white),
            family = "Times New Roman", size = 4.3) +
  facet_wrap(~outcome_en, nrow = 1) +
  scale_fill_gradient2(low = "#F2F2F2", mid = "#D4D4D4", high = "#454545",
                       midpoint = 0, limits = c(-1.5, 1.5),
                       breaks = log2(c(.5, 1, 2)), labels = c("0.5", "1", "2"),
                       name = "Adjusted OR") +
  scale_colour_manual(values = c("FALSE" = ink, "TRUE" = "white"), guide = "none") +
  scale_y_continuous(limits = c(.5, 4.5), breaks = 1:4, labels = rev(narrative_names)) +
  labs(x = "Video emotion", y = "Main narrative object",
       caption = NULL) +
  theme_aejmc(12) +
  theme(axis.line = element_blank(), axis.ticks = element_blank(),
        panel.grid = element_blank(), legend.position = "bottom",
        strip.text = element_text(size = 12, face = "bold"))
save_figure(p4, "figure4_rq3b_narrative_targets_weighted", 10.3, 4.3)

# Figure 5: comment-pooled gender hostility by video gender generalization.
pathway <- target_pathway[target_pathway$pathway == "Gender-targeted hostility" &
                            target_pathway$term == "gender_generalization", ]
if (nrow(pathway) != 1 || sum(generalization$n_det_comments) != 395234)
  stop("Gender-generalization figure data do not match the weighted package")
generalization$score <- as.integer(generalization$gender_generalization_score)
p5 <- ggplot(generalization, aes(score, pooled_gender_hostility_pct)) +
  geom_errorbar(aes(ymin = pooled_ci95_low_pct, ymax = pooled_ci95_high_pct),
                width = .10, colour = middle, linewidth = .6) +
  geom_point(shape = 21, size = 3.0, fill = dark, colour = ink) +
  scale_x_continuous(breaks = 0:3) +
  scale_y_continuous(breaks = 0:5, limits = c(0, 5.1),
                     labels = function(x) sprintf("%.0f%%", x)) +
  labs(x = "Video gender generalization (0–3)",
       y = "Pooled gender-hostile comment rate", caption = NULL) +
  theme_aejmc(11) +
  theme(panel.grid.major.y = element_line(colour = "#E5E5E5", linewidth = .3))
save_figure(p5, "figure5_gender_generalization_hostility_weighted", 7.0, 4.8)

# Manuscript Figure 3 combines the two complementary RQ3a results.
p3_panel <- p3 +
  labs(title = "A. Attack targets by context") +
  theme(legend.position = "top", legend.text = element_text(size = 8.5),
        plot.title.position = "panel",
        plot.title = element_text(size = 11, face = "bold", hjust = .5),
        axis.text = element_text(size = 9))
p5_panel <- p5 +
  labs(title = "B. Gender generalization") +
  theme(plot.title.position = "panel",
        plot.title = element_text(size = 11, face = "bold", hjust = .5),
        axis.title = element_text(size = 10), axis.text = element_text(size = 9))
p3_combined <- p3_panel + p5_panel +
  plot_layout(widths = c(1.3, 1))
save_figure(p3_combined, "figure3_rq3a_targets_and_generalization_weighted", 10.2, 4.4)

writeLines(c(
  "# ICA 2027 comment-weighted figures",
  "",
  "All figures use Times New Roman and the AEJMC grayscale palette; PNG files are 300 DPI and PDFs are vector graphics.",
  "",
  "- Figure 1: comment-pooled observed rates by intensity, with full-control M3 adjusted OR and p in each facet label; 398 model videos and 373,185 determinate comments. Lines are descriptive, not fitted values.",
  "- Figure 2: adjusted incivility rates by sadness intensity and context with video-cluster robust 95% CIs; hollow points flag cells with fewer than five observed videos.",
  "- Figure 3: target composition among 19,100 classifiable incivil comments; percentages are recalculated within each context after excluding 638 undetermined targets. The chi-square test in the manuscript uses all five source categories.",
  "- Figure 4: two compact matrices of adjusted ORs for hostility toward women and men by video emotion and narrative object; cells are point estimates, not significance tests.",
  "- Figure 5: observed pooled gender-targeted hostility by video gender generalization (0–3) with video-cluster robust 95% CIs; the adjusted OR is reported in the manuscript note.",
  "- Manuscript Figure 3: `figure3_rq3a_targets_and_generalization_weighted` combines the target-composition result and the gender-generalization result into a two-panel RQ3a figure.",
  "- Table 1A–1D: video descriptive statistics, four-emotion intensity distributions, video categories, and comment outcomes. The pooled incivility rate is 4.99%; the source CSV's 4.69% video-equal rate is intentionally omitted.",
  "",
  "Data: `output/paper_tables_and_figure_data/`. Rebuild with `python3 -m hostility.export_ica2027_paper_weighted` and `Rscript hostility/plot_ica2027_paper_weighted.R`."
), file.path(figure_dir, "README.md"))
cat("Created five comment-weighted AEJMC figures in", figure_dir, "\n")
