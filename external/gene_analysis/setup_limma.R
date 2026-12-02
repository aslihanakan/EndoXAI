
lib <- commandArgs(trailingOnly = TRUE)[1]
.libPaths(c(lib, .libPaths()))
options(timeout = 600)

if (!requireNamespace("limma", quietly = TRUE)) {
    BiocManager::install(
        "limma",
        lib = lib,
        ask = FALSE,
        update = FALSE,
        type = "binary"
    )
}

library(limma)
cat("LIMMA_OK:", as.character(packageVersion("limma")), "\n")
