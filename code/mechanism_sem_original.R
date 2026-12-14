args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) stop("Supply an output directory and a city CSV.")
suppressPackageStartupMessages(library(lavaan))

output <- file.path(args[1], "figure3b_paths.csv")
if (file.exists(output)) stop("Output already exists. Choose another directory.")
input <- args[2]
if (!file.exists(input) || dir.exists(input)) stop("Supply the shared-pixel city_means.csv file.")

cities <- read.csv(input)
vars <- c("Shade", "Received", "DSR", "DayLST", "ST", "Wind", "BMSI")
stopifnot(all(c("city_id", vars) %in% names(cities)), !anyNA(cities$city_id),
          !anyDuplicated(cities$city_id), all(is.finite(as.matrix(cities[vars]))))
x <- scale(cities[vars], scale = FALSE)
sd0 <- sqrt(colMeans(x^2))
stopifnot(all(sd0 > 0), qr(x)$rank == length(vars))
z <- as.data.frame(sweep(x, 2L, sd0, "/"))

# The two exogenous variances are fixed to their standardized values,
# as in the semopy implementation. Their covariance is estimated.
model <- "
    Wind ~ BMSI
    Shade ~ BMSI
    Received ~ Shade + DSR
    DayLST ~ Received + Wind
    ST ~ DayLST + Received + Wind + BMSI
    BMSI ~~ DSR
    Shade ~~ DSR
    Wind ~~ DSR
    Wind ~~ Shade
    BMSI ~~ 1*BMSI
    DSR ~~ 1*DSR
"
fit <- sem(model, data = z, estimator = "ML", fixed.x = FALSE,
           meanstructure = FALSE, auto.cov.y = FALSE, auto.cov.lv.x = FALSE,
           control = list(iter.max = 10000, eval.max = 20000))
stopifnot(lavInspect(fit, "converged"), lavInspect(fit, "post.check"))
paths <- subset(parameterEstimates(fit, standardized = TRUE), op == "~")
edges <- paste(paths$rhs, paths$lhs)
displayed <- c("BMSI Wind", "BMSI Shade", "Shade Received", "DSR Received",
          "Received DayLST", "Wind DayLST", "DayLST ST", "BMSI ST")
stopifnot(!anyDuplicated(edges), setequal(edges, c(displayed, "Received ST", "Wind ST")))
selected <- paths[match(displayed, edges), c("rhs", "lhs", "std.all")]
names(selected) <- c("From", "To", "Standardized beta")
stopifnot(all(is.finite(selected[[3]])))
dir.create(args[1], recursive = TRUE, showWarnings = FALSE)
write.csv(selected, output, row.names = FALSE)
