#!/usr/bin/env Rscript
options(stringsAsFactors = FALSE)
args <- commandArgs(trailingOnly = TRUE)
data_dir <- if (length(args) >= 1) args[[1]] else "output/paper_tables_and_figure_data"
out_dir <- if (length(args) >= 2) args[[2]] else "output/figures_ica2027_weighted_final"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
read_data <- function(name) read.csv(file.path(data_dir, name),
                                      fileEncoding = "UTF-8-BOM", check.names = FALSE)
source <- read_data("table1_sample_descriptives.csv")
emotion_groups <- read_data("fig1a_rq1_emotion_intensity_means.csv")
stopifnot(nrow(source) == 36, nrow(emotion_groups) == 16)
fmt_count <- function(x) formatC(x, format = "f", digits = 0, big.mark = ",")
fmt_num <- function(x) formatC(x, format = "f", digits = 2, big.mark = ",")

continuous <- source[grepl("^A\\.", source$panel), ]
categories <- source[grepl("^B\\.", source$panel), ]
comments <- source[grepl("^C\\.", source$panel), ]
stopifnot(nrow(continuous) == 12, nrow(categories) == 12, nrow(comments) == 12)
video <- data.frame(
  Characteristic = c("Content context", paste0("  ", c("Marriage & family", "Violence & safety",
                             "Work & social roles", "Gender norms & policy")),
                     "Narrative object (valid N=399)",
                     paste0("  ", c("Women's experience", "Men's experience",
                                     "Gender relations", "Institutions & society")),
                     "Duration (seconds)", "Video likes",
                     "Gender generalization (0–3)", "Video hostility (0–3)"),
  `n (%) / Mean (SD)` = rep("", 14), Median = rep("", 14), check.names = FALSE)
for (i in 1:4) {
  video[i + 1, 2] <- sprintf("%s (%.2f%%)", fmt_count(categories$mean_or_count[i]),
                             categories$sd_or_pct[i])
  video[i + 6, 2] <- sprintf("%s (%.2f%%)", fmt_count(categories$mean_or_count[i + 4]),
                             categories$sd_or_pct[i + 4])
}
for (i in seq_along(c(7, 8, 5, 6))) {
  row <- continuous[c(7, 8, 5, 6)[i], ]
  video[i + 10, 2] <- sprintf("%s (%s)", fmt_num(row$mean_or_count), fmt_num(row$sd_or_pct))
  video[i + 10, 3] <- fmt_num(row$median)
}
stopifnot(sum(categories$mean_or_count[1:4]) == 400,
          sum(categories$mean_or_count[5:8]) == 399)

emotion_names <- c(anger = "Anger", disgust = "Disgust", fear = "Fear", sadness = "Sadness")
emotions <- data.frame(Emotion = unname(emotion_names), `Mean (SD)` = "",
                       `Valid N` = "", `0` = "", `1` = "", `2` = "", `3` = "",
                       check.names = FALSE)
for (i in seq_along(emotion_names)) {
  emo <- names(emotion_names)[i]
  group <- emotion_groups[emotion_groups$emotion == emo, ]
  group <- group[order(group$score), ]
  valid <- sum(group$n_videos)
  stopifnot(nrow(group) == 4, identical(group$score, 0:3),
            valid == continuous$valid_n[i])
  emotions[i, 2] <- sprintf("%s (%s)", fmt_num(continuous$mean_or_count[i]),
                             fmt_num(continuous$sd_or_pct[i]))
  emotions[i, 3] <- fmt_count(valid)
  for (score in 0:3)
    emotions[i, score + 4] <- sprintf("%s (%.1f%%)",
                                     fmt_count(group$n_videos[score + 1]),
                                     100 * group$n_videos[score + 1] / valid)
}

selected <- c(1, 2, 3, 4, 5, 11, 12)
comment_labels <- c("Raw first-level comments", "Eligible text comments",
                    "Determinate civil/incivil comments", "Civil comments",
                    "Incivil comments", "Any anti-women hostility",
                    "Any anti-men hostility")
outcomes <- data.frame(Measure = comment_labels,
                       Comments = vapply(comments$mean_or_count[selected], fmt_count, character(1)),
                       Percent = sprintf("%.2f%%", comments$sd_or_pct[selected]),
                       check.names = FALSE)
stopifnot(comments$mean_or_count[3] == comments$mean_or_count[4] + comments$mean_or_count[5],
          comments$mean_or_count[5] == 19738,
          abs(100 * comments$mean_or_count[5] / comments$mean_or_count[3] - 4.99) < .01,
          outcomes$Percent[5] == "4.99%")

ink <- "#222222"
gp <- function(size = 8.3, bold = FALSE, color = ink)
  grid::gpar(fontfamily = "Times New Roman", fontsize = size,
             fontface = if (bold) "bold" else "plain", col = color)
draw_panel <- function(data, title, widths, top, step, group_rows = integer()) {
  stopifnot(abs(sum(widths) - 1) < 1e-9, length(widths) == ncol(data))
  x0 <- .06
  span <- .88
  left <- x0 + span * c(0, cumsum(widths)[-length(widths)])
  right <- x0 + span * cumsum(widths)
  grid::grid.text(title, x = x0, y = top, just = c("left", "center"), gp = gp(9.2, TRUE))
  grid::grid.lines(c(x0, x0 + span), c(top - .017, top - .017),
                   gp = grid::gpar(lwd = 1.2, col = ink))
  for (j in seq_len(ncol(data)))
    grid::grid.text(names(data)[j],
                    x = if (j == 1) left[j] else right[j], y = top - .041,
                    just = c(if (j == 1) "left" else "right", "center"), gp = gp(8.1, TRUE))
  grid::grid.lines(c(x0, x0 + span), c(top - .058, top - .058),
                   gp = grid::gpar(lwd = .65, col = ink))
  for (i in seq_len(nrow(data))) {
    y <- top - .076 - (i - 1) * step
    for (j in seq_len(ncol(data)))
      grid::grid.text(as.character(data[i, j]),
                      x = if (j == 1) left[j] + .004 else right[j] - .004,
                      y = y, just = c(if (j == 1) "left" else "right", "center"),
                      gp = gp(if (j == 1 && i %in% group_rows) 8.4 else 8.0,
                              j == 1 && i %in% group_rows))
  }
  bottom <- top - .076 - (nrow(data) - 1) * step - step * .6
  grid::grid.lines(c(x0, x0 + span), c(bottom, bottom),
                   gp = grid::gpar(lwd = 1.2, col = ink))
  bottom
}
draw <- function() {
  grid::grid.newpage()
  grid::grid.text("Table 1. Sample descriptive statistics", x = .06, y = .984,
                  just = c("left", "top"), gp = gp(13, TRUE))
  draw_panel(video, "A. Video features and narrative context (N=400)",
             c(.52, .31, .17), top = .94, step = .0215, group_rows = c(1, 6))
  draw_panel(emotions, "B. Four negative-emotion intensity distributions",
             c(.14, .15, .10, .1525, .1525, .1525, .1525),
             top = .54, step = .030)
  draw_panel(outcomes, "C. First-level comment outcomes",
             c(.56, .24, .20), top = .33, step = .0245)
  grid::grid.text("Percentages: eligible/raw; determinate/eligible; outcome rates/determinate comments.\nAnti-women and anti-men counts include comments targeting both groups.",
                  x = .06, y = .069, just = c("left", "top"), gp = gp(7.4, color = "#4D4D4D"))
}
stem <- file.path(out_dir, "table1_integrated_sample_onepage")
grDevices::cairo_pdf(paste0(stem, ".pdf"), width = 8.3, height = 11.7,
                     family = "Times New Roman", bg = "white")
draw(); grDevices::dev.off()
ragg::agg_png(paste0(stem, ".png"), width = 8.3, height = 11.7,
              units = "in", res = 300, background = "white")
draw(); grDevices::dev.off()

escape_tex <- function(x) {
  x <- gsub("&", "\\&", x, fixed = TRUE)
  gsub("%", "\\%", x, fixed = TRUE)
}
tex_panel <- function(data, title) {
  newline <- paste0(" ", strrep("\\", 2))
  c(sprintf("\\multicolumn{%d}{l}{\\textbf{%s}}%s",
            ncol(data), escape_tex(title), newline),
    "\\toprule", paste0(paste(escape_tex(names(data)), collapse = " & "), newline),
    "\\midrule",
    vapply(seq_len(nrow(data)), function(i)
      paste0(paste(escape_tex(as.character(data[i, ])), collapse = " & "), newline),
      character(1)),
    "\\bottomrule")
}
tex <- c("% Requires booktabs; set Times New Roman in the manuscript.",
         "\\begin{table}[t]", "\\centering", "\\caption{Sample descriptive statistics}",
         "\\small", "\\begin{tabular}{lrr}",
         tex_panel(video, "A. Video features and narrative context (N=400)"),
         "\\end{tabular}", "\\vspace{0.7em}", "\\begin{tabular}{lrrrrrr}",
         tex_panel(emotions, "B. Four negative-emotion intensity distributions"),
         "\\end{tabular}", "\\vspace{0.7em}", "\\begin{tabular}{lrr}",
         tex_panel(outcomes, "C. First-level comment outcomes"),
         "\\end{tabular}",
         "\\par\\footnotesize Percentages: eligible/raw; determinate/eligible; outcome rates/determinate comments.",
         "\\end{table}")
writeLines(tex, paste0(stem, ".tex"), useBytes = TRUE)
cat("Created one-page Table 1 with pooled incivility rate 4.99%.\n")
