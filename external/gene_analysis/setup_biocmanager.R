
lib <- commandArgs(trailingOnly = TRUE)[1]
.libPaths(c(lib, .libPaths()))

cat("STEP_1: Library ready\n")
flush.console()

options(timeout = 600)
options(repos = c(CRAN = "https://cloud.r-project.org"))

cat("STEP_2: Checking BiocManager\n")
flush.console()

if (!requireNamespace("BiocManager", quietly = TRUE)) {
    cat("STEP_3: Installing BiocManager\n")
    flush.console()
    install.packages("BiocManager", lib = lib, type = "binary")
}

cat("BIOCMANAGER_OK:",
    as.character(packageVersion("BiocManager")), "\n")
