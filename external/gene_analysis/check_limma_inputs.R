
args <- commandArgs(trailingOnly = TRUE)
.libPaths(c(args[1], .libPaths()))
data_dir <- args[2]

library(limma)

expr <- read.csv(
    file.path(data_dir, "candidate_expression_probe_level.csv"),
    row.names = 1,
    check.names = FALSE
)

meta <- read.csv(
    file.path(data_dir, "paired_candidate_metadata.csv"),
    check.names = FALSE,
    fileEncoding = "UTF-8-BOM"
)

stopifnot(
    !anyDuplicated(meta$sample_code),
    setequal(colnames(expr), meta$sample_code)
)

meta <- meta[match(colnames(expr), meta$sample_code), ]

stopifnot(
    identical(colnames(expr), meta$sample_code),
    all(vapply(expr, is.numeric, logical(1))),
    all(is.finite(as.matrix(expr)))
)

cat("Prob sayisi:", nrow(expr), "\n")
cat("Ornek sayisi:", ncol(expr), "\n")
print(table(meta$analysis_group))
cat("DATA_CHECK_OK\n")
