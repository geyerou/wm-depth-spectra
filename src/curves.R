suppressPackageStartupMessages(library(mgcv))
root <- commandArgs(TRUE)[1]

# Use one random intercept per participant for both modalities.
for (mode in c("functional", "structural")) {
  structural <- mode == "structural"
  z <- file.path(root, "work", mode)
  o <- file.path(root, mode)
  dir.create(o, showWarnings = FALSE)
  r <- read.csv(file.path(z, 'design.csv'), stringsAsFactors = FALSE)
  ids <- c('HCPD', 'HCPY', 'HCPA')
  nm <- c('welch_power', 'perAF', 'mu', 'f50', 'beta', 'fraction', 'resid60')
  if (structural) nm <- "t1t2"
  set.seed(20261216)
  r$co <- factor(r$co, levels = ids)
  r$pid <- factor(r$pid)
  repeats <- if (structural) 1L else 4L
  stopifnot(nrow(r) == 877 * repeats, all(table(r$pid) == repeats))
  d <- seq(.025, .995, .01)
  con <- file(file.path(z, 'y.bin'), 'rb')
  yy <- matrix(readBin(con, numeric(), n = length(nm)*nrow(r)*98, size = 8, endian = 'little'), ncol = length(nm))
  close(con)
  if (!structural) r$sp <- r$ss*r$pe
  raw <- r[rep(seq_len(nrow(r)), each = 98),]
  raw$d <- rep(d, nrow(r))
  rownames(raw) <- NULL
  write_m <- function (mat, name) writeBin(as.numeric(t(mat)), file.path(z, paste0(name, '.bin')), size = 8, endian = 'little')

  run <- function (gr, k) {
    set.seed(20261216)
    pooled <- gr == 'A'
    take <- if (pooled) rep(TRUE, nrow(raw)) else raw$co == gr
    dat <- droplevels(raw[take,])
    rownames(dat) <- NULL
    if (!structural) {
      for (g in levels(dat$co)) {
        for (tag in c("fb", "fw", "ss", "pe", "sp")) {
          dat[[paste0(tag, g)]] <- as.numeric(dat$co == g)*dat[[tag]]
        }
      }
    }
    vary <- c("sx", grep("^(fb|fw|ss|pe|sp)HCP", names(dat), value = TRUE))
    ka <- if (pooled || gr == 'HCPA') 8 else 5
    rhs <- paste(c(
      if (pooled) 'co',
      sprintf("s(age,bs='cr',k=%d)", ka),
      if (pooled) "s(d,by=co,bs='cr',k=8)" else "s(d,bs='cr',k=8)",
      sprintf("ti(age,d,bs=c('cr','cr'),k=c(%d,8))", ka),
      "s(pid,bs='re')",
      sprintf("s(d,by=%s,bs='cr',k=5)", vary)
    ), collapse = ' + ')
    dat$y <- yy[take, k]
    warnings <- character()

    fit <- withCallingHandlers(
      bam(as.formula(paste('y ~', rhs)), data = dat, method = 'fREML', discrete = 5000, nthreads = 2),
      warning = function (w) {
        warnings <<- c(warnings, conditionMessage(w))
        invokeRestart('muffleWarning')
      }
    )
    stopifnot(fit$converged, all(is.finite(coef(fit))), fit$rank == length(coef(fit)))
    tag0 <- paste(gr, nm[k], sep = '_')
    sm <- fit$smooth
    labels <- vapply(sm, function (a)a$label, character(1))
    ind <- function (s) s$first.para:s$last.para
    bs <- sm[!grepl('pid|:(fw|ss|pe|sp)HCP', labels)]
    ri <- sm[[which(labels == 's(pid)')]]
    active <- c(1:fit$nsdf, unlist(lapply(bs, ind)))
    nc <- length(active)

    M <- function (dd) {
      mm <- if (pooled) model.matrix(~co, data = dd) else matrix(1, nrow(dd), 1)
      cbind(mm, do.call(cbind, lapply(bs, function (s)PredictMat(s, dd))))
    }
    b <- coef(fit)[active]

    # Average out centred scan terms before exporting the population design.

    target <- if (structural) dat else dat[dat$ss<0 & dat$pe<0,]
    train <- M(target)
    f <- fitted(fit)
    if (!structural) {
      by_scan <- aperm(array(f, c(98, 4, nlevels(dat$pid))), c(1, 3, 2))
      f <- rowMeans(matrix(by_scan, ncol = 4))
    }
    err <- max(abs(f-train%*%b-rep(coef(fit)[ind(ri)], each = 98)))
    if (err >= 1e-6) stop("Population design does not reproduce fitted values")

    grd <- sort(unique(c(
      seq(min(dat$age), max(dat$age), length.out = if (pooled) 165 else 75),
      (8:90)[8:90 >= min(dat$age) & 8:90 <= max(dat$age)]
    )))
    big <- target[rep(1, length(grd)*98),]
    big$age <- rep(grd, each = 98)
    big$d <- rep(d, length(grd))
    big$sx <- 0
    for (n in vary) big[[n]] <- 0

    # Cohort differences are functions of depth only. Compute the standardization offset once.
    big$co <- factor(rep(levels(dat$co)[1], nrow(big)), levels = levels(dat$co))
    offset <- 0
    if (pooled) {
      first <- big[1:98,]
      temp <- M(first)
      for (i in 2:3) {
        first$co <- factor(rep(ids[i], 98), levels = ids)
        offset <- offset+(M(first)-temp)*mean(r$co == ids[i])
      }
    }

    Xp <- M(big)
    if (pooled) Xp <- Xp+offset[rep(1:98, length(grd)),]
    plus <- minus <- big
    plus$age <- big$age+.001
    minus$age <- big$age-.001
    Xv <- (M(plus)-M(minus))/.002
    out <- data.frame(Age = big$age, D = big$d, Estimate = drop(Xp%*%b), Derivative = drop(Xv%*%b))
    write.csv(out, file.path(o, paste0(tag0, '.csv')), row.names = FALSE)
    if (pooled) {
      pen <- matrix(0, nc, nc)
      for (s in bs) {
        m <- match(ind(s), active)
        for (l in seq_along(s$S))pen[m, m] <- pen[m, m]+fit$sp[s$first.sp+l-1]*s$S[[l]]
      }
      lambda <- fit$sp[ri$first.sp]*ri$S[[1]][1, 1]
      write_m(train, paste0('train', k))
      write_m(Xp, paste0('grid', k))
      write_m(Xv, paste0('gradient', k))
      write_m(pen, paste0('penalty', k))
      write_m(c(lambda, b), paste0('coef', k))
    }
    it <- ind(sm[[grep('^ti', labels)]])
    diagnostics <- data.frame(
      Group = gr, Metric = nm[k], N = nlevels(dat$pid), Rows = nrow(dat), Rank = fit$rank,
      Npop = nc, EDF = sum(fit$edf), InteractionEDF = sum(fit$edf[it]),
      RMSE = sqrt(mean(residuals(fit)^2)), Check = err, Converged = fit$converged,
      Warning = paste(unique(warnings), collapse = ' | ')
    )
    message(tag0)
    diagnostics
  }

  diags <- list()
  for (gr in c('A', ids)) {
    for (k in seq_along(nm)) {
      diags[[length(diags)+1]] <- run(gr, k)
      write.csv(do.call(rbind, diags), file.path(o, 'gam_diagnostics.csv'), row.names = FALSE)
      invisible(gc())
    }
  }
}
