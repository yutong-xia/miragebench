# Run the authors' unmodified TiMINo on one record and write its verdict to disk.
#
# TiMINo's R code is upstream's own release,
# https://people.tuebingen.mpg.de/jpeters/onlineCodeTimino.zip, BSD-2-Clause per its own COPYING
# file. It is neither vendored nor redistributed here and is not our contribution.
#
# The release is sourced as-is from the configured vendor/codeTimino directory. Nothing here changes
# timino_dag, its defaults, or its refusal paths: this file moves one record in and one
# adjacency matrix out, and it exists only because TiMINo is R and the benchmark is Python.
#
# ENCODING, which is the whole difficulty. timino_dag returns either a bare scalar NA or a
# p x p matrix over {0, 1, -1, NA}, and the difference between a scalar NA and an all-NA
# matrix is the difference between its two refusal paths. R's NA does not survive a naive
# numeric write, and a writer that emitted "NA" as an empty field would arrive on the Python
# side as a zero, which reads as "this pair was considered and rejected" when it in fact means
# "the method refused to answer". Every cell is therefore encoded to an integer with NA mapped
# to the sentinel -9, and the scalar case is flagged by its own key rather than inferred from
# a one-by-one matrix. The Python side never sees a 0 that was an NA.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 8) {
    stop("usage: timino_run.R <code_dir> <in_file> <out_file> <alpha> <max_lag> <instant> <confounder_check> <seed>")
}
code_dir <- args[1]
in_file  <- args[2]
out_file <- args[3]
alpha    <- as.numeric(args[4])
max_lag  <- as.integer(args[5])
instant  <- as.integer(args[6])
conf_chk <- as.integer(args[7])
seed     <- as.integer(args[8])

# The authors' README: "Using alpha = 0 always outputs a result ... in this case the result is
# always a fully connected DAG." A refusal rate measured at alpha = 0 would be zero by
# construction, so the refusal rate this run measures would be destroyed rather than measured.
if (!is.finite(alpha) || alpha <= 0) {
    stop("alpha must be a finite positive number; alpha = 0 makes refusal impossible by construction")
}

M <- as.matrix(read.table(in_file))
storage.mode(M) <- "double"
dimnames(M) <- NULL

# startup.R sources its utilities by relative path, so it is sourced from its own directory and
# the working directory is put back afterwards.
owd <- setwd(code_dir)
source("startup.R")
setwd(owd)

set.seed(seed)
t0 <- proc.time()[["elapsed"]]
d <- timino_dag(M, alpha = alpha, max_lag = max_lag, model = traints_linear,
                indtest = indtestts_crosscov, confounder_check = conf_chk,
                instant = instant, output = FALSE)
elapsed <- proc.time()[["elapsed"]] - t0

SENTINEL_NA <- -9L
encode <- function(v) {
    v <- suppressWarnings(as.numeric(v))
    ifelse(is.na(v), SENTINEL_NA, as.integer(round(v)))
}

lines <- c(paste0("sentinel_na=", SENTINEL_NA),
           paste0("elapsed_s=", format(elapsed, digits = 6)),
           paste0("r_version=", paste(R.version$major, R.version$minor, sep = ".")),
           paste0("alpha=", alpha),
           paste0("max_lag=", max_lag),
           paste0("instant=", instant),
           paste0("confounder_check=", conf_chk),
           paste0("seed=", seed))

if (is.matrix(d)) {
    code <- matrix(encode(d), nrow(d), ncol(d))
    write.table(code, file = paste0(out_file, ".mat"), row.names = FALSE,
                col.names = FALSE, quote = FALSE)
    lines <- c(lines, "kind=matrix", paste0("n=", nrow(d)))
} else {
    # A bare scalar. Under the frozen settings this is the no-sink-node refusal or the
    # final-independence-test refusal; both return NA, and both are recorded as scalars rather
    # than widened into a matrix here, so the classifier sees the path that was taken.
    lines <- c(lines, "kind=scalar", "n=0",
               paste0("scalar_code=", encode(d)[1]),
               paste0("scalar_length=", length(d)))
}

writeLines(lines, out_file)
