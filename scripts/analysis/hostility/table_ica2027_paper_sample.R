#!/usr/bin/env Rscript
options(stringsAsFactors = FALSE)
args <- commandArgs(trailingOnly = TRUE)
data_dir <- if (length(args) >= 1) args[[1]] else "output/paper_tables_and_figure_data"
out_dir <- if (length(args) >= 2) args[[2]] else "output/figures_ica2027_weighted_final"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
source_data <- read.csv(file.path(data_dir, "table1_sample_descriptives.csv"),
                        fileEncoding = "UTF-8-BOM", check.names = FALSE)
stopifnot(nrow(source_data) == 36)
source_data <- source_data[!grepl("视频等权均值|Unweighted video-mean", source_data$variable), ]
stopifnot(nrow(source_data) == 33,
          !any(grepl("视频等权均值|Unweighted video-mean", source_data$variable)))

fmt_num <- function(x, digits = 2) {
  if (is.na(x)) return("—")
  formatC(x, format = "f", digits = digits, big.mark = ",")
}
fmt_count <- function(x) formatC(x, format = "f", digits = 0, big.mark = ",")
continuous <- source_data[grepl("^A\\.", source_data$panel), ]
continuous$label <- c("Anger (0–3)", "Disgust (0–3)", "Fear (0–3)",
                      "Sadness (0–3)", "Gender generalization (0–3)",
                      "Video hostility (0–3)", "Duration (seconds)",
                      "Video likes", "Eligible comments per video")
stopifnot(nrow(continuous) == 9)
table_a <- data.frame(
  Variable = continuous$label,
  N = vapply(continuous$valid_n, fmt_count, character(1)),
  Mean = vapply(continuous$mean_or_count, fmt_num, character(1)),
  SD = vapply(continuous$sd_or_pct, fmt_num, character(1)),
  Median = vapply(continuous$median, fmt_num, character(1)),
  Min = vapply(continuous$min, fmt_num, character(1)),
  Max = vapply(continuous$max, fmt_num, character(1)))

emotion_distribution <- read.csv(file.path(data_dir, "fig1a_rq1_emotion_intensity_means.csv"),
                                 fileEncoding = "UTF-8-BOM", check.names = FALSE)
emotion_names <- c(anger = "Anger", disgust = "Disgust", fear = "Fear", sadness = "Sadness")
stopifnot(nrow(emotion_distribution) == 16,
          identical(sort(unique(emotion_distribution$score)), 0:3))
table_emotions <- data.frame(Emotion = unname(emotion_names), check.names = FALSE)
valid_emotion_n <- vapply(names(emotion_names), function(emo)
  sum(emotion_distribution$n_videos[emotion_distribution$emotion == emo]), integer(1))
stopifnot(identical(unname(valid_emotion_n), c(400L, 400L, 398L, 400L)))
table_emotions$`Valid videos` <- vapply(valid_emotion_n, fmt_count, character(1))
for (score in 0:3) {
  counts <- vapply(names(emotion_names), function(emo) {
    row <- emotion_distribution[emotion_distribution$emotion == emo &
                                emotion_distribution$score == score, ]
    stopifnot(nrow(row) == 1)
    as.integer(row$n_videos)
  }, integer(1))
  table_emotions[[paste0("Score ", score)]] <- sprintf("%s (%.1f%%)",
                                                    vapply(counts, fmt_count, character(1)),
                                                    100 * counts / valid_emotion_n)
}

categorical <- source_data[grepl("^B\\.", source_data$panel), ]
categorical$label <- c("Marriage & family", "Violence & safety", "Work & social roles",
                       "Gender norms & policy", "Women's experience", "Men's experience",
                       "Gender relations", "Institutions & society",
                       "News & event report", "Opinion & commentary",
                       "Knowledge & explanation", "Drama & personal narrative")
stopifnot(nrow(categorical) == 12,
          sum(categorical$mean_or_count[1:4]) == 400,
          sum(categorical$mean_or_count[5:8]) == 399,
          sum(categorical$mean_or_count[9:12]) == 400)
table_b <- data.frame(
  Variable = categorical$label,
  Videos = vapply(categorical$mean_or_count, fmt_count, character(1)),
  Percent = sprintf("%.2f", categorical$sd_or_pct))
groups_b <- c("Content context (N = 400)" = 1,
              "Narrative object (N = 399)" = 5,
              "Video format (N = 400)" = 9)

comments <- source_data[grepl("^C\\.", source_data$panel), ]
comments$label <- c("Raw first-level comments", "Eligible text comments",
                    "Determinate civil/incivil comments", "Civil comments",
                    "Incivil comments", "  Non-gendered incivility",
                    "  Anti-women only", "  Anti-men only",
                    "  Both genders", "  Target undetermined",
                    "Any anti-women (includes both)",
                    "Any anti-men (includes both)")
stopifnot(nrow(comments) == 12,
          comments$mean_or_count[5] == sum(comments$mean_or_count[6:10]),
          comments$mean_or_count[11] == comments$mean_or_count[7] + comments$mean_or_count[9],
          comments$mean_or_count[12] == comments$mean_or_count[8] + comments$mean_or_count[9] + 1)
table_c <- data.frame(
  Variable = comments$label,
  Comments = vapply(comments$mean_or_count, fmt_count, character(1)),
  Percent = sprintf("%.2f", comments$sd_or_pct))

render_panel <- function(dat, stem, title, widths, group_at = NULL, note = NULL) {
  n <- nrow(dat)
  group_rows <- if (is.null(group_at)) 0 else length(group_at)
  total_rows <- n + group_rows
  height <- max(3.8, 1.48 + total_rows * 0.27 + if (is.null(note)) 0 else 0.5)
  draw <- function() {
    grid::grid.newpage()
    grid::pushViewport(grid::viewport(x = .5, y = .5, width = .92, height = .9))
    grid::grid.text(title, x = 0, y = 1, just = c("left", "top"),
                    gp = grid::gpar(fontfamily = "Times New Roman", fontsize = 12,
                                    fontface = "bold", col = "#222222"))
    top <- .90
    row_step <- .70 / (total_rows + 2)
    x_left <- c(0, cumsum(widths)[-length(widths)])
    x_right <- cumsum(widths)
    grid::grid.lines(c(0, 1), c(top, top), gp = grid::gpar(lwd = 1.2, col = "#222222"))
    for (j in seq_len(ncol(dat))) {
      grid::grid.text(names(dat)[j], x = if (j == 1) x_left[j] else x_right[j],
                      y = top - row_step * .67,
                      just = c(if (j == 1) "left" else "right", "center"),
                      gp = grid::gpar(fontfamily = "Times New Roman", fontsize = 9,
                                      fontface = "bold", col = "#222222"))
    }
    grid::grid.lines(c(0, 1), c(top - row_step * 1.33, top - row_step * 1.33),
                     gp = grid::gpar(lwd = .7, col = "#222222"))
    slot <- 1.5
    for (i in seq_len(n)) {
      if (!is.null(group_at) && i %in% group_at) {
        label <- names(group_at)[match(i, group_at)]
        grid::grid.text(label, x = 0, y = top - row_step * (slot + .45),
                        just = c("left", "center"),
                        gp = grid::gpar(fontfamily = "Times New Roman", fontsize = 9,
                                        fontface = "bold", col = "#222222"))
        slot <- slot + 1
      }
      y <- top - row_step * (slot + .45)
      for (j in seq_len(ncol(dat))) {
        grid::grid.text(as.character(dat[i, j]),
                        x = if (j == 1) x_left[j] + .012 else x_right[j] - .012,
                        y = y, just = c(if (j == 1) "left" else "right", "center"),
                        gp = grid::gpar(fontfamily = "Times New Roman", fontsize = 8.5,
                                        col = "#222222"))
      }
      slot <- slot + 1
    }
    bottom <- top - row_step * (slot + .15)
    grid::grid.lines(c(0, 1), c(bottom, bottom),
                     gp = grid::gpar(lwd = 1.2, col = "#222222"))
    if (!is.null(note)) {
      grid::grid.text(note, x = 0, y = bottom - row_step * .7,
                      just = c("left", "top"),
                      gp = grid::gpar(fontfamily = "Times New Roman", fontsize = 7.5,
                                      col = "#4D4D4D"))
    }
    grid::popViewport()
  }
  pdf_path <- file.path(out_dir, paste0(stem, ".pdf"))
  grDevices::cairo_pdf(pdf_path, width = 8.2, height = height,
                       family = "Times New Roman", bg = "white")
  draw()
  grDevices::dev.off()
  png_path <- file.path(out_dir, paste0(stem, ".png"))
  ragg::agg_png(png_path, width = 8.2, height = height, units = "in",
                res = 300, background = "white")
  draw()
  grDevices::dev.off()
}

render_panel(table_a, "table1a_video_descriptives", "Table 1A. Video-level descriptive statistics",
             c(.37, .07, .11, .11, .10, .08, .16))
render_panel(table_emotions, "table1b_emotion_distribution", "Table 1B. Four negative-emotion intensity distributions",
             c(.18, .14, .17, .17, .17, .17),
             note = "Cells are video counts (within-emotion %). Fear has two uncodeable videos (valid N=398).")
render_panel(table_b, "table1c_video_categories", "Table 1C. Video categories",
             c(.68, .16, .16), group_at = groups_b,
             note = "Percentages use the valid N of each category group.")
render_panel(table_c, "table1d_comment_outcomes", "Table 1D. Comment-level outcomes",
             c(.68, .16, .16),
             note = paste("Outcome percentages use 395,234 determinate comments.",
                          "One anti-men comment has an undetermined women target (U);",
                          "it is included in 'Any anti-men' and 'Target undetermined'."))

tex_escape <- function(x) {
  x <- gsub("&", "\\&", x, fixed = TRUE)
  x <- gsub("%", "\\%", x, fixed = TRUE)
  x
}
tex_panel <- function(dat, title, spec, group_at = NULL) {
  lines <- c(sprintf("\\begin{tabular}{%s}", spec), "\\toprule",
             paste(names(dat), collapse = " & ") |> paste0(" \\\\"), "\\midrule")
  for (i in seq_len(nrow(dat))) {
    if (!is.null(group_at) && i %in% group_at) {
      label <- names(group_at)[match(i, group_at)]
      lines <- c(lines, sprintf("\\multicolumn{%d}{l}{\\textit{%s}} \\\\",
                                ncol(dat), tex_escape(label)))
    }
    lines <- c(lines, paste(tex_escape(as.character(dat[i, ])), collapse = " & ") |>
                 paste0(" \\\\"))
  }
  c(sprintf("%% %s", title), lines, "\\bottomrule", "\\end{tabular}", "")
}
tex <- c("% Requires \\usepackage{booktabs}; font: Times New Roman in the manuscript.",
         tex_panel(table_a, "Table 1A. Video-level descriptive statistics", "lrrrrrr"),
         tex_panel(table_emotions, "Table 1B. Emotion intensity distributions", "lrrrrr"),
         tex_panel(table_b, "Table 1C. Video categories", "lrr", groups_b),
         tex_panel(table_c, "Table 1D. Comment-level outcomes", "lrr"),
         "% Table 1D: pooled incivility is 4.99%; outcome percentages use 395,234 determinate comments.",
         "% One anti-men comment has an undetermined women target (U); it is included in both 'Any anti-men' and 'Target undetermined'.")
writeLines(tex, file.path(out_dir, "table1_three_line.tex"), useBytes = TRUE)
cat("Exported 4 Table 1 panels, including emotion distributions and pooled incivility 4.99%.\n")
