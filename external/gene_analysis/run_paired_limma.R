
args <- commandArgs(trailingOnly = TRUE)
.libPaths(c(args[1], .libPaths()))
data_dir <- args[2]
output_dir <- args[3]

library(limma)

expr <- read.csv(
    file.path(data_dir, "paired_person_expression.csv"),
    row.names = 1,
    check.names = FALSE
)

meta <- read.csv(
    file.path(data_dir, "paired_person_metadata.csv"),
    colClasses = "character",
    check.names = FALSE,
    fileEncoding = "UTF-8-BOM"
)

stopifnot(
    !anyDuplicated(meta$analysis_sample_id),
    setequal(colnames(expr), meta$analysis_sample_id)
)

meta <- meta[match(colnames(expr), meta$analysis_sample_id), ]
expr <- as.matrix(expr)

stopifnot(
    identical(colnames(expr), meta$analysis_sample_id),
    is.numeric(expr),
    all(is.finite(expr))
)

meta$person_id <- factor(meta$person_id)
meta$analysis_group <- factor(
    meta$analysis_group,
    levels = c("patient_peritoneum", "peritoneal_lesion")
)

stopifnot(
    !anyNA(meta$analysis_group),
    nlevels(meta$person_id) == 20,
    all(table(meta$person_id, meta$analysis_group) == 1)
)

# Kişi etkisi + lezyonun PP'ye göre etkisi
design <- model.matrix(
    ~ person_id + analysis_group,
    data = meta
)

stopifnot(qr(design)$rank == ncol(design))

fit <- lmFit(expr, design)
fit <- eBayes(fit)

coefficient <- "analysis_groupperitoneal_lesion"

results <- topTable(
    fit,
    coef = coefficient,
    number = Inf,
    adjust.method = "BH",
    sort.by = "P"
)

results <- data.frame(
    Probe_Id = rownames(results),
    results,
    row.names = NULL
)

write.csv(
    results,
    file.path(output_dir, "paired_limma_probe_results.csv"),
    row.names = FALSE
)

write.csv(
    design,
    file.path(output_dir, "paired_limma_design.csv"),
    row.names = TRUE
)

capture.output(
    sessionInfo(),
    file = file.path(output_dir, "limma_session_info.txt")
)

significant <- results$adj.P.Val < 0.05

cat("Test edilen prob:", nrow(results), "\n")
cat("FDR < 0.05 olan prob:", sum(significant), "\n")
cat("Lezyonda yuksek:",
    sum(significant & results$logFC > 0), "\n")
cat("Lezyonda dusuk:",
    sum(significant & results$logFC < 0), "\n")
cat("DEG_ANALYSIS_OK\n")
