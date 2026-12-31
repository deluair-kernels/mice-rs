args <- commandArgs(TRUE)
pool <- args[1] == "pool"
d <- data.table::fread(args[2], nThread=1)
set.seed(42)
if (pool) {
    panels <- split(d[d$imp>0, ], by="imp")
    start <- Sys.time()
    fits <- lapply(panels, function(frame) lm(ln_wage ~ tenure, data=frame))
    b <- do.call(rbind, lapply(fits, coef))
    v <- Reduce("+", lapply(fits, vcov))/length(fits) + (1+1/length(fits))*cov(b)
    result <- c(colMeans(b), v[1,1], v[1,2], v[2,2])
} else {
    start <- Sys.time()
    obs <- which(!is.na(d$tenure))
    mis <- which(is.na(d$tenure))
    fit <- lm(tenure ~ ln_wage, data=d[obs, ])
    scores <- fitted(fit)
    ix <- order(scores)
    sorted <- scores[ix]
    L <- chol(vcov(fit))
    df <- df.residual(fit)
    completed <- replicate(10, {
        beta <- coef(fit) + drop(rnorm(2) %*% L)*sqrt(df/rchisq(1,df))
        q <- beta[1]+beta[2]*d$ln_wage[mis]
        pos <- findInterval(q,sorted)
        x <- d$tenure
        chosen <- vapply(seq_along(q),function(i){
            candidates <- seq(max(1,pos[i]-4),min(length(ix),pos[i]+5))
            k <- candidates[order(abs(sorted[candidates]-q[i]))[sample.int(5,1)]]
            sorted[k]
        }, numeric(1))
        lo <- findInterval(chosen,sorted,left.open=TRUE)
        hi <- findInterval(chosen,sorted)
        x[mis] <- d$tenure[obs[ix[lo+1+floor(runif(length(lo))*(hi-lo))]]]
        x
    })
    result <- mean(completed[mis, ])
}
elapsed <- as.numeric(difftime(Sys.time(),start,units="secs"))*1000
cat(sprintf("%.17g", c(elapsed,result)), "\n")
