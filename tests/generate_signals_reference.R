#!/usr/bin/env Rscript
# Run from the colocx package root with R coloc 5.2.3 and jsonlite installed.
# These deterministic summary statistics do not use random sampling.
Sys.setenv(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
suppressPackageStartupMessages(library(coloc))
stopifnot(as.character(packageVersion("coloc")) == "5.2.3")
n <- 14L
snps <- sprintf("rs%02d", seq_len(n))
maf <- seq(0.18, 0.44, length.out=n)
ld <- outer(seq_len(n), seq_len(n), function(i,j) 0.28^abs(i-j))
dimnames(ld) <- list(snps, snps)
make_dataset <- function(effects, N, sdY, estimate_sdY=FALSE, offset=0) {
    # Effects are standardized noncentralities, projected through signed LD.
    z <- as.vector(ld %*% effects) + offset * sin(seq_len(n))
    vb <- sdY^2 / (N * 2 * maf * (1-maf))
    d <- list(snp=snps, beta=z*sqrt(vb), varbeta=vb, MAF=maf,
              N=N, type="quant", LD=ld)
    if(!estimate_sdY) d$sdY <- sdY
    d
}
effect <- function(indices, values) {
    e <- numeric(n)
    e[indices] <- values
    e
}
boundary <- make_dataset(effect(c(3,11), c(7.1,5.8)), 12000, 1, offset=0.02)
boundary$LD[3,8] <- boundary$LD[8,3] <- 0.1
binary <- make_dataset(effect(c(3,11), c(7.2,5.7)), 20000, 1, offset=0.04)
binary$type <- "cc"
binary$s <- 0.35
binary$sdY <- NULL
binary$beta <- binary$beta / sqrt(binary$s * (1 - binary$s))
binary$varbeta <- binary$varbeta / (binary$s * (1 - binary$s))
cases <- list(
    mask_boundary=list(
        description="A correlation of exactly 0.1 between a lead and a variant exercises the masking boundary",
        d1=boundary, d2=make_dataset(effect(8,6.1), 11000, 1.2)),
    case_control=list(
        description="A case-control trait and a quantitative trait share a secondary signal",
        d1=binary, d2=make_dataset(effect(11,6.2), 10000, 1.1)),

    correlated_pair=list(
        description="Adjacent causal signals with r=0.28 are merged by masking but resolved by conditioning",
        d1=make_dataset(effect(c(4,5), c(6.4,5.4)), 12000, 1, offset=0.02),
        d2=make_dataset(effect(c(4,5), c(6.1,-5.5)), 14000, 1.1, offset=-0.02)),
    shared_secondary=list(
        description="Two separated signals per trait with shared secondary signal and nonzero AR(1) LD",
        d1=make_dataset(effect(c(3,11), c(7.1,5.8)), 12000, 1, offset=0.04),
        d2=make_dataset(effect(c(5,11), c(6.8,5.5)), 14000, 1.1, offset=-0.03)),
    asymmetric=list(
        description="Two signals in trait one and one shared signal in trait two",
        d1=make_dataset(effect(c(3,11), c(6.9,-5.7)), 16000, 0.9, offset=0.02),
        d2=make_dataset(effect(3,6.2), 10000, 1.2, offset=-0.04)),
    estimated_sdY=list(
        description="Both phenotype standard deviations estimated from varbeta, MAF and N",
        d1=make_dataset(effect(c(4,12), c(6.5,5.3)), 9000, 1.3, TRUE, 0.03),
        d2=make_dataset(effect(c(4,10), c(6.1,-5.4)), 11000, 0.8, TRUE, -0.02)),
    weak_signals=list(
        description="Neither trait exceeds the default significance threshold and strongest marginal SNPs are used",
        d1=make_dataset(effect(4,2.1), 12000, 1, offset=0.1),
        d2=make_dataset(effect(10,-1.8), 13000, 1.1, offset=-0.08))
)
settings <- list(p1=1e-4, p2=1e-4, p12=1e-5, maxhits=3,
                 r2thr=0.01, pthr=1e-6, mode="iterative")
quiet <- function(expr) {
    invisible(capture.output(value <- suppressWarnings(suppressMessages(expr))))
    value
}
serialize_dataset <- function(d) {
    d$LD <- unname(d$LD)
    d
}
output <- lapply(names(cases), function(name) {
    x <- cases[[name]]
    expected <- lapply(c("mask", "cond"), function(method) {
        ans <- quiet(do.call(coloc.signals,
                            c(list(dataset1=x$d1, dataset2=x$d2, method=method), settings)))
        hits <- lapply(list(x$d1,x$d2), function(d) {
            h <- quiet(finemap.signals(d, method=method, maxhits=settings$maxhits,
                                       r2thr=settings$r2thr, pthr=settings$pthr))
            list(snp=unname(names(h)), z=unname(h))
        })
        list(summary=as.data.frame(ans$summary), results=as.data.frame(ans$results),
             priors=as.list(ans$priors), finemap=hits,
             max_pp_h4=max(ans$summary$PP.H4.abf))
    })
    names(expected) <- c("mask", "cond")
    list(name=name, description=x$description,
         dataset1=serialize_dataset(x$d1), dataset2=serialize_dataset(x$d2), expected=expected)
})
fixture <- list(reference=list(package="coloc", version=as.character(packageVersion("coloc")),
                               R_version=as.character(getRversion()),
                               settings=settings,
                               generation="Rscript tests/generate_signals_reference.R",
                               notes="LD rows and columns follow snp order. JSON null represents R NA or absent signal lists. finemap records hits before strongest-SNP fallback. Full summary and per-SNP results preserve upstream behavior."),
                cases=output)
jsonlite::write_json(fixture, "tests/data/signals_reference.json", pretty=TRUE,
                     auto_unbox=TRUE, digits=NA, na="null", null="null", dataframe="rows")
for(x in output) {
    cat(x$name, "mask rows", nrow(x$expected$mask$summary),
        "cond rows", nrow(x$expected$cond$summary),
        "mask max H4", x$expected$mask$max_pp_h4,
        "cond max H4", x$expected$cond$max_pp_h4, "\n")
}
