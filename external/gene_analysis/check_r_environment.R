
lib <- commandArgs(trailingOnly = TRUE)[1]
.libPaths(c(lib, .libPaths()))
library(limma)
cat("LIMMA_OK:", as.character(packageVersion("limma")), "\n")
