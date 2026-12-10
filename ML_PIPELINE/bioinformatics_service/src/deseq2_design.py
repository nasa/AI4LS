# src/deseq2_design.py
#
# DESeq2 with covariates in the design (e.g. ~ source_dataset + condition, so the flight effect is estimated
# within OSD studies). Kept in Python as an R string so no Dockerfile change is needed; sourced once at start.
# Used only when the request names covariate_columns; without them the original deseq2_wrapper.R runs.

DESIGN_R = r'''
run_deseq2_design <- function(count_file, meta_file, control, treatment, out_dir,
                              padj_threshold, lfc_threshold, covariates) {
  suppressPackageStartupMessages(library(DESeq2))
  counts <- as.matrix(read.csv(count_file, row.names = 1, check.names = FALSE))
  meta <- read.csv(meta_file, stringsAsFactors = FALSE, check.names = FALSE, colClasses = "character")
  rownames(meta) <- meta$sample
  meta <- meta[meta$condition %in% c(control, treatment), , drop = FALSE]
  if (length(unique(meta$condition)) < 2)
    stop(sprintf("need samples of both '%s' and '%s'; found: %s", control, treatment,
                 paste(unique(meta$condition), collapse = ", ")))
  counts <- counts[, meta$sample, drop = FALSE]
  counts[is.na(counts)] <- 0
  counts <- round(counts)
  storage.mode(counts) <- "integer"
  meta$condition <- factor(meta$condition, levels = c(control, treatment))

  # Add each covariate unless it has one level or is confounded with what is already in the design
  used <- character(0)
  notes <- character(0)
  for (cv in covariates) {
    if (!cv %in% colnames(meta)) { notes <- c(notes, sprintf("%s: not in the data, left out", cv)); next }
    meta[[cv]] <- factor(meta[[cv]])
    if (nlevels(meta[[cv]]) < 2) { notes <- c(notes, sprintf("%s: one level, left out", cv)); next }
    mm <- model.matrix(as.formula(paste("~", paste(c(used, cv, "condition"), collapse = " + "))), meta)
    if (qr(mm)$rank < ncol(mm)) {
      notes <- c(notes, sprintf("%s: confounded with the condition (no level has both groups), left out", cv))
      next
    }
    used <- c(used, cv)
  }
  design_txt <- paste("~", paste(c(used, "condition"), collapse = " + "))

  dds <- DESeqDataSetFromMatrix(countData = counts, colData = meta, design = as.formula(design_txt))
  dds <- DESeq(dds, quiet = TRUE)
  res <- results(dds, contrast = c("condition", treatment, control), alpha = padj_threshold)
  df <- as.data.frame(res)
  write.csv(df, file.path(out_dir, "deseq2_all_results.csv"))
  write.csv(as.data.frame(colData(dds))[, c(used, "condition"), drop = FALSE],
            file.path(out_dir, "design_samples.csv"))

  sig <- !is.na(df$padj) & df$padj < padj_threshold & abs(df$log2FoldChange) > lfc_threshold
  up <- sig & df$log2FoldChange > 0
  down <- sig & df$log2FoldChange < 0

  png(file.path(out_dir, "volcano_plot.png"), width = 1000, height = 800, res = 120)
  p <- pmax(df$pvalue, 1e-300)
  plot(df$log2FoldChange, -log10(p), pch = 20, cex = 0.5,
       col = ifelse(up, "#c0392b", ifelse(down, "#2471a3", "#bdbdbd")),
       xlab = sprintf("log2 fold change (%s vs %s)", treatment, control), ylab = "-log10 p-value",
       main = sprintf("DESeq2 %s: %d up, %d down", design_txt, sum(up), sum(down)))
  abline(v = c(-lfc_threshold, lfc_threshold), lty = 2, col = "grey50")
  dev.off()
  png(file.path(out_dir, "ma_plot.png"), width = 1000, height = 800, res = 120)
  plotMA(res, alpha = padj_threshold, main = design_txt)
  dev.off()

  list(num_genes = nrow(df), num_significant = sum(sig), num_upregulated = sum(up),
       num_downregulated = sum(down), num_samples = ncol(counts), design = design_txt,
       note = paste(notes, collapse = "; "))
}
'''
