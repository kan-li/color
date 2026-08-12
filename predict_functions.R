###############################################
# Prediction Functions (Shiny-ready)
#
# Pure, stateless functions for applying trained
# models to new patient data.
#
# Two operating modes:
#
#   Local mode  (default)
#     Models are pre-trained and saved as .rds files.
#     Load all 8 once with load_prediction_models(),
#     then call predict_patient() for each new patient.
#
#   Efficient / memory mode
#     Call predict_patient_efficient().  For each
#     outcome it fits XCHG + XGHC models, predicts,
#     optionally saves to disk, then immediately
#     removes the model objects and calls gc() before
#     moving to the next outcome.  At most 2 model
#     objects are in RAM at any one time.
#
# Public API:
#   load_prediction_models(model_dir)
#   validate_patient_data(patient_df)
#   predict_binary_risk(model, patient_df)
#   compute_patient_rmst(model, patient_df, taus)
#   compute_weighted_score(risk_table, rmst_table, weights)
#   plot_survival_panel(models, patient_df, patient_id)
#   predict_patient(models, patient_df, patient_id, weights)
#   predict_patient_efficient(patient_df, data_dir,
#       storage_mode, model_dir, weights, rf_params, patient_id)
###############################################

library(randomForestSRC)
library(ggplot2)
library(gridExtra)
library(dplyr)

# ── Required predictor variables ───────────────────────────────────────────
PRED_VARS <- c(
  "Comorbidity", "ASA", "BMI", "Age", "Sex", "NAC",
  "Colon", "Right.colon", "R0", "RFA", "KRAS", "Alllapo",
  "Bilor", "Liver.number", "Liver.size", "Differatiation",
  "T.stage", "N.stage", "CEA", "Extra.metastases",
  "Postoperative.chemotherapy", "Major.liver.resection",
  "Blood.loss", "Operation.time", "Transfusion"
)

FACTOR_VARS <- c(
  "Comorbidity", "ASA", "Sex", "NAC", "Colon", "Right.colon",
  "R0", "RFA", "KRAS", "Alllapo", "Bilor", "Differatiation",
  "T.stage", "N.stage", "Extra.metastases",
  "Postoperative.chemotherapy", "Major.liver.resection", "Transfusion"
)

NUMERIC_VARS   <- setdiff(PRED_VARS, FACTOR_VARS)
LANDMARK_TIMES <- c(12, 36, 60)  # months

WEIGHTS <- c(major_comp = 0.58, cci_binary = 0.08, pfs_12m = 0.12, os_36m = 0.22)

# Default RF parameters used in efficient mode
DEFAULT_RF_PARAMS <- list(
  ntree      = 1000,
  nsplit     = 3,
  importance = TRUE,
  na.action  = "na.impute",
  seed       = 1233
)

# Model file names (local mode)
MODEL_FILES <- list(
  major_complication_xchg = "final_major_complication_xchg.rds",
  major_complication_xghc = "final_major_complication_xghc.rds",
  cci_binary_xchg         = "final_cci_binary_xchg.rds",
  cci_binary_xghc         = "final_cci_binary_xghc.rds",
  pfs_xchg                = "final_pfs_xchg.rds",
  pfs_xghc                = "final_pfs_xghc.rds",
  os_xchg                 = "final_os_xchg.rds",
  os_xghc                 = "final_os_xghc.rds"
)

# ============================================================
# load_prediction_models
#
# Loads all 8 trained model .rds files from model_dir.
# Call once at startup (e.g. in Shiny global.R).
#
# @param model_dir  Path to folder containing final_*.rds
# @return Named list of model objects
# ============================================================

load_prediction_models <- function(model_dir = "./model") {
  models <- vector("list", length(MODEL_FILES))
  names(models) <- names(MODEL_FILES)
  for (key in names(MODEL_FILES)) {
    path <- file.path(model_dir, MODEL_FILES[[key]])
    if (!file.exists(path)) {
      stop(sprintf(
        "Model file not found: %s\nRun train_final_models.R first.", path
      ))
    }
    models[[key]] <- readRDS(path)
    message(sprintf("  Loaded: %s", MODEL_FILES[[key]]))
  }
  message(sprintf("All 8 models loaded from: %s", model_dir))
  models
}

# ============================================================
# validate_patient_data
#
# Checks all 25 PRED_VARS are present and coerces types.
# Returns a cleaned copy of the predictor columns only.
#
# @param patient_df  data.frame (one or more rows)
# @return Cleaned data.frame (PRED_VARS columns only)
# ============================================================

validate_patient_data <- function(patient_df) {
  missing_cols <- setdiff(PRED_VARS, colnames(patient_df))
  if (length(missing_cols) > 0) {
    stop(sprintf(
      "Missing required predictor column(s):\n  %s",
      paste(missing_cols, collapse = ", ")
    ))
  }
  df <- patient_df[, PRED_VARS, drop = FALSE]
  for (v in FACTOR_VARS)  if (!is.factor(df[[v]]))   df[[v]] <- as.factor(df[[v]])
  for (v in NUMERIC_VARS) if (!is.numeric(df[[v]]))  df[[v]] <- suppressWarnings(as.numeric(as.character(df[[v]])))
  n_na <- sum(is.na(df))
  if (n_na > 0)
    warning(sprintf("%d NA value(s) in patient data — RF will impute (na.action='na.impute').", n_na))
  invisible(df)
}

# ============================================================
# predict_binary_risk
#
# Applies a fitted binary RF model to new patient data.
#
# @param model       list(fit.m, threshold)
# @param patient_df  data.frame of predictor values
# @return list(prob, class, threshold)
# ============================================================

predict_binary_risk <- function(model, patient_df) {
  df      <- validate_patient_data(patient_df)
  df$AVAL <- factor(0, levels = c(0, 1))   # dummy outcome column

  tryCatch({
    pred <- predict(model$fit.m, newdata = df, na.action = "na.impute")
    prob <- as.numeric(pred$predicted[, 2])
    thr  <- if (!is.null(model$threshold) && !is.na(model$threshold)) as.numeric(model$threshold) else 0.5
    list(prob = prob, class = as.integer(prob > thr), threshold = thr)
  }, error = function(e) {
    warning(sprintf("Binary prediction failed: %s", e$message))
    n <- nrow(df)
    list(prob = rep(NA_real_, n), class = rep(NA_integer_, n), threshold = NA_real_)
  })
}

# ── Internal: trapezoidal RMST integration ─────────────────────────────────

.compute_rmst <- function(survival_matrix, time_points, tau) {
  idx <- which(time_points <= tau)
  if (length(idx) == 0L) { warning(sprintf("No time points <= %g. NA returned.", tau)); return(rep(NA_real_, nrow(survival_matrix))) }
  t_use <- c(0, time_points[idx])
  s_use <- cbind(1, survival_matrix[, idx, drop = FALSE])
  if (tail(t_use, 1) < tau) { t_use <- c(t_use, tau); s_use <- cbind(s_use, s_use[, ncol(s_use)]) }
  rmst <- numeric(nrow(s_use))
  for (j in seq_len(length(t_use) - 1L))
    rmst <- rmst + (t_use[j+1L] - t_use[j]) * (s_use[,j] + s_use[,j+1L]) / 2
  rmst
}

# ============================================================
# compute_patient_rmst
#
# Predicts RMST at specified horizons for new patients.
#
# @param model       list(fit.m, ...)
# @param patient_df  data.frame of predictor values
# @param taus        time horizons in months
# @return Named list of numeric vectors, one per tau
# ============================================================

compute_patient_rmst <- function(model, patient_df, taus = LANDMARK_TIMES) {
  df      <- validate_patient_data(patient_df)
  df$AVAL <- 0; df$EVNT <- 0   # dummy survival columns
  na_res  <- setNames(lapply(taus, function(t) rep(NA_real_, nrow(df))), paste0("RMST_", taus, "m"))
  tryCatch({
    pred <- predict(model$fit.m, newdata = df, na.action = "na.impute")
    setNames(lapply(taus, function(t) .compute_rmst(pred$survival, pred$time.interest, t)),
             paste0("RMST_", taus, "m"))
  }, error = function(e) { warning(sprintf("RMST failed: %s", e$message)); na_res })
}

# ── Internal: G-mean optimal threshold from OOB predictions ───────────────
# Used in efficient mode (no dependency on functions.R).

.gmean_threshold <- function(fit.m) {
  probs  <- fit.m$predicted.oob[, 2]
  actual <- as.integer(fit.m$yvar) - 1L
  thrs   <- seq(0.1, 0.9, by = 0.01)
  gm     <- sapply(thrs, function(t) {
    pred <- as.integer(probs > t)
    tp <- sum(pred == 1L & actual == 1L); tn <- sum(pred == 0L & actual == 0L)
    fn <- sum(pred == 0L & actual == 1L); fp <- sum(pred == 1L & actual == 0L)
    sens <- if ((tp + fn) > 0L) tp / (tp + fn) else 0
    spec <- if ((tn + fp) > 0L) tn / (tn + fp) else 0
    sqrt(sens * spec)
  })
  thrs[which.max(gm)]
}

# ── Internal: single-panel KM curve ──────────────────────────────────────

.make_km_plot <- function(model, patient_row, y_label, title_text,
                          landmark_times = LANDMARK_TIMES) {
  row_df       <- as.data.frame(patient_row)
  row_df$AVAL  <- 0; row_df$EVNT <- 0
  row_df <- row_df[, intersect(names(row_df), c(PRED_VARS, "AVAL", "EVNT")), drop = FALSE]
  tmp    <- predict(model$fit.m, newdata = row_df, na.action = "na.impute")
  pred_df <- data.frame(time = tmp$time.interest, prob = as.numeric(tmp$survival[1, ]))
  lm_idx  <- sapply(landmark_times, function(t) { idx <- which(model$fit.m$time.interest <= t); if (!length(idx)) NA_integer_ else tail(idx, 1L) })
  lm_prob <- ifelse(is.na(lm_idx), NA_real_, round(pred_df$prob[lm_idx], 3))

  p <- ggplot(pred_df, aes(x = time, y = prob)) +
    geom_line(linewidth = 0.85, color = "steelblue4") +
    scale_y_continuous(breaks = seq(0, 1, 0.1), limits = c(0, 1)) +
    scale_x_continuous(breaks = seq(0, 72, 12), limits = c(0, 72)) +
    labs(title = title_text, x = "Time (Months)", y = y_label) +
    theme_bw(base_size = 11) +
    theme(plot.title = element_text(size = 10, face = "bold"))

  for (i in seq_along(landmark_times)) {
    t_i <- landmark_times[i]; s_i <- lm_prob[i]
    if (!is.na(s_i))
      p <- p +
        annotate("segment", x=0, xend=t_i, y=s_i, yend=s_i, linetype="dashed", color="grey50", linewidth=0.4) +
        annotate("segment", x=t_i, xend=t_i, y=0, yend=s_i, linetype="dashed", color="grey50", linewidth=0.4) +
        annotate("point", x=t_i, y=s_i, color="red", size=2.2) +
        annotate("text", x=t_i, y=s_i, label=format(s_i, nsmall=3), vjust=-0.65, hjust=-0.25, size=3.5, color="red", fontface="bold")
  }
  p
}

# ============================================================
# compute_weighted_score
#
# Computes a composite score for each surgical sequence model
# from the four key prediction outputs and recommends the
# sequence with the higher score.
#
# Score formula (per model):
#   score = w_mc  * (- major_comp_prob)
#         + w_cci * (- cci_binary_prob)
#         + w_pfs * (pfs_rmst_12m / 12)
#         + w_os  * (os_rmst_36m  / 36)
#
# Binary terms are entered as negative probabilities (lower risk → higher score).
# RMST terms are normalised by their ceiling (12 m and 36 m).
# With default weights of 1 the composite score lies roughly in (-2, 2).
#
# @param risk_table  data.frame from predict_patient()$risk_table
# @param rmst_table  data.frame from predict_patient()$rmst_table
# @param weights     Named numeric vector; names: major_comp,
#                    cci_binary, pfs_12m, os_36m
# @return data.frame(Model, Score_XCHG or Score, Recommended)
# ============================================================

compute_weighted_score <- function(
    risk_table,
    rmst_table,
    weights = WEIGHTS
) {
  w <- weights

  get_val <- function(tbl, ep, model, col) {
    v <- tbl[[col]][tbl$Endpoint == ep & tbl$Model == model]
    if (!length(v) || all(is.na(v))) NA_real_ else as.numeric(v[[1]])
  }

  score_for <- function(m) {
    mc  <- get_val(risk_table, "Major Complication", m, "Probability")
    cci <- get_val(risk_table, "CCI Binary",         m, "Probability")
    pfs <- get_val(rmst_table, "PFS",                m, "RMST_12m")
    os  <- get_val(rmst_table, "OS",                 m, "RMST_36m")
    w[["major_comp"]]  * (-mc)         +
    w[["cci_binary"]]  * (-cci)        +
    w[["pfs_12m"]]     * (pfs / 12)   +
    w[["os_36m"]]      * (os  / 36)
  }

  s_xchg <- score_for("XCHG")
  s_xghc <- score_for("XGHC")

  recommended <- if (is.na(s_xchg) || is.na(s_xghc)) NA_character_ else if (s_xchg >= s_xghc) "XCHG" else "XGHC"

  data.frame(
    Model            = c("XCHG", "XGHC"),
    Weighted_Score   = c(s_xchg, s_xghc),
    Weights_Used     = paste0("mc=", w["major_comp"], " cci=", w["cci_binary"],
                              " pfs12m=", w["pfs_12m"], " os36m=", w["os_36m"]),
    Recommended      = c(recommended == "XCHG", recommended == "XGHC"),
    stringsAsFactors = FALSE
  )
}

# ============================================================
# plot_survival_panel
#
# Creates a 2×2 grid of individual survival curves:
#
#   [ PFS – XCHG model ]  [ PFS – XGHC model ]
#   [  OS – XCHG model ]  [  OS – XGHC model ]
#
# Requires a pre-loaded model list (local mode).
# In efficient mode the panel is built inside
# predict_patient_efficient() one sub-plot at a time.
#
# @param models      Named list from load_prediction_models()
# @param patient_df  One-row data.frame of predictor values
# @param patient_id  Label for plot titles
# @return gtable (print / ggsave)
# ============================================================

plot_survival_panel <- function(models, patient_df, patient_id = "Patient",
                                model_labels = c(XCHG = "XCHG", XGHC = "XGHC")) {
  df    <- validate_patient_data(patient_df)
  lbl_x <- as.character(model_labels[["XCHG"]])
  lbl_g <- as.character(model_labels[["XGHC"]])
  grid.arrange(
    .make_km_plot(models$pfs_xchg, df, "Progression-Free Survival", paste0("PFS \u2013 ", lbl_x)),
    .make_km_plot(models$pfs_xghc, df, "Progression-Free Survival", paste0("PFS \u2013 ", lbl_g)),
    .make_km_plot(models$os_xchg,  df, "Overall Survival",          paste0("OS  \u2013 ", lbl_x)),
    .make_km_plot(models$os_xghc,  df, "Overall Survival",          paste0("OS  \u2013 ", lbl_g)),
    ncol = 2, nrow = 2,
    top  = "Predicted Patient Survival Curves"
  )
}

# ============================================================
# predict_patient   [LOCAL MODE]
#
# Applies 8 pre-loaded models to new patient(s) and returns:
#   $risk_table     — binary risk (major complication, CCI binary)
#   $rmst_table     — RMST at 12/36/60 months (PFS, OS)
#   $surv_plot      — 2×2 survival panel (single patient only)
#   $weighted_score — composite score + recommendation
#
# @param models      Named list from load_prediction_models()
# @param patient_df  data.frame (one or more rows)
# @param patient_id  Character ID for titles
# @param weights     Named numeric; see compute_weighted_score()
# @return list(risk_table, rmst_table, surv_plot, weighted_score)
# ============================================================

predict_patient <- function(models, patient_df,
                            patient_id   = "Patient",
                            weights      = WEIGHTS,
                            model_labels = c(XCHG="XCHG", XGHC="XGHC")) {
  df <- validate_patient_data(patient_df)
  n  <- nrow(df)

  # Binary predictions
  r_mc_xchg  <- predict_binary_risk(models$major_complication_xchg, df)
  r_mc_xghc  <- predict_binary_risk(models$major_complication_xghc, df)
  r_cci_xchg <- predict_binary_risk(models$cci_binary_xchg, df)
  r_cci_xghc <- predict_binary_risk(models$cci_binary_xghc, df)

  risk_table <- data.frame(
    Patient     = if (n == 1L) patient_id else paste0("Patient_", seq_len(n)),
    Endpoint    = rep(c("Major Complication", "CCI Binary"), each = 2L),
    Model       = rep(c("XCHG", "XGHC"), 2L),
    Probability = c(r_mc_xchg$prob[1], r_mc_xghc$prob[1], r_cci_xchg$prob[1], r_cci_xghc$prob[1]),
    Risk_Class  = c(r_mc_xchg$class[1], r_mc_xghc$class[1], r_cci_xchg$class[1], r_cci_xghc$class[1]),
    Threshold   = c(r_mc_xchg$threshold, r_mc_xghc$threshold, r_cci_xchg$threshold, r_cci_xghc$threshold),
    stringsAsFactors = FALSE
  )
  risk_table$Risk_Label <- ifelse(risk_table$Risk_Class == 1L, "High Risk", "Low Risk")

  # Per-endpoint preferred sequence (lower risk = better for binary)
  risk_table$Preferred_Seq <- NA_character_
  for (ep in c("Major Complication", "CCI Binary")) {
    xp <- risk_table$Probability[risk_table$Endpoint == ep & risk_table$Model == "XCHG"]
    gp <- risk_table$Probability[risk_table$Endpoint == ep & risk_table$Model == "XGHC"]
    ps <- if (is.na(xp) | is.na(gp)) NA_character_ else if (xp < gp) "XCHG" else if (gp < xp) "XGHC" else NA_character_
    risk_table$Preferred_Seq[risk_table$Endpoint == ep] <- ps
  }

  # RMST predictions
  pfs_rmst_xchg <- compute_patient_rmst(models$pfs_xchg, df)
  pfs_rmst_xghc <- compute_patient_rmst(models$pfs_xghc, df)
  os_rmst_xchg  <- compute_patient_rmst(models$os_xchg,  df)
  os_rmst_xghc  <- compute_patient_rmst(models$os_xghc,  df)

  rmst_table <- data.frame(
    Patient  = if (n == 1L) patient_id else paste0("Patient_", seq_len(n)),
    Endpoint = rep(c("PFS", "OS"), each = 2L),
    Model    = rep(c("XCHG", "XGHC"), 2L),
    RMST_12m = c(pfs_rmst_xchg[["RMST_12m"]][1], pfs_rmst_xghc[["RMST_12m"]][1],
                 os_rmst_xchg[["RMST_12m"]][1],  os_rmst_xghc[["RMST_12m"]][1]),
    RMST_36m = c(pfs_rmst_xchg[["RMST_36m"]][1], pfs_rmst_xghc[["RMST_36m"]][1],
                 os_rmst_xchg[["RMST_36m"]][1],  os_rmst_xghc[["RMST_36m"]][1]),
    RMST_60m = c(pfs_rmst_xchg[["RMST_60m"]][1], pfs_rmst_xghc[["RMST_60m"]][1],
                 os_rmst_xchg[["RMST_60m"]][1],  os_rmst_xghc[["RMST_60m"]][1]),
    stringsAsFactors = FALSE
  )

  # Per-endpoint preferred sequence (higher RMST = better for survival)
  rmst_table$Preferred_Seq <- NA_character_
  for (ep in c("PFS", "OS")) {
    ref <- if (ep == "PFS") "RMST_12m" else "RMST_36m"
    xr  <- rmst_table[[ref]][rmst_table$Endpoint == ep & rmst_table$Model == "XCHG"]
    gr  <- rmst_table[[ref]][rmst_table$Endpoint == ep & rmst_table$Model == "XGHC"]
    ps  <- if (is.na(xr) | is.na(gr)) NA_character_ else if (xr > gr) "XCHG" else if (gr > xr) "XGHC" else NA_character_
    rmst_table$Preferred_Seq[rmst_table$Endpoint == ep] <- ps
  }

  # Survival plot (single patient only)
  surv_plot <- if (n == 1L) {
    tryCatch(plot_survival_panel(models, df, patient_id, model_labels),
             error = function(e) { warning(paste("Survival plot failed:", e$message)); NULL })
  } else {
    message("Multiple patients: surv_plot is NULL. Use plot_survival_panel() per row.")
    NULL
  }

  # Weighted composite score
  weighted_score <- compute_weighted_score(risk_table, rmst_table, weights)

  list(
    risk_table     = risk_table,
    rmst_table     = rmst_table,
    surv_plot      = surv_plot,
    weighted_score = weighted_score
  )
}

# ============================================================
# predict_patient_efficient   [EFFICIENT / MEMORY MODE]
#
# Trains and predicts one outcome at a time, removing model
# objects from RAM before fitting the next.  At most 2 model
# objects (XCHG + XGHC for one endpoint) are in memory at
# any moment.
#
# When storage_mode = "local" (default): models are also saved
# to model_dir as .rds files so they can be reused later with
# load_prediction_models() + predict_patient().
#
# When storage_mode = "memory": models are discarded after
# prediction without writing to disk.
#
# Survival plots are built one sub-panel at a time (only the
# ggplot objects, not the model) so 4 ggplot objects accumulate
# while no more than 1 rfsrc model is in RAM at once.
#
# Returns the same structure as predict_patient():
#   list(risk_table, rmst_table, surv_plot, weighted_score)
#
# @param patient_df    One-row data.frame of predictor values
# @param data_dir      Path to folder with clean_data_xchg.rdata
#                      and clean_data_xghc.rdata
# @param storage_mode  "local" (save to disk) or "memory" (discard)
# @param model_dir     Where to save if storage_mode == "local"
# @param weights       Named numeric; see compute_weighted_score()
# @param rf_params     List of rfsrc parameters
# @param patient_id    Character ID for plot titles
# ============================================================

predict_patient_efficient <- function(
    patient_df,
    data_dir      = "./data",
    storage_mode  = c("local", "memory"),
    model_dir     = "./model",
    weights       = WEIGHTS,
    model_labels  = c(XCHG = "XCHG", XGHC = "XGHC"),
    rf_params     = DEFAULT_RF_PARAMS,
    patient_id    = "Patient"
) {
  storage_mode <- match.arg(storage_mode)
  df           <- validate_patient_data(patient_df)

  # Paths to training data
  xchg_path <- file.path(data_dir, "clean_data_xchg.rdata")
  xghc_path <- file.path(data_dir, "clean_data_xghc.rdata")
  if (!file.exists(xchg_path)) stop("Not found: ", xchg_path)
  if (!file.exists(xghc_path)) stop("Not found: ", xghc_path)

  if (storage_mode == "local" && !dir.exists(model_dir))
    dir.create(model_dir, recursive = TRUE)

  # ── Load training data ─────────────────────────────────────────────────
  message("Loading training data...")
  env_x <- new.env(parent = emptyenv())
  load(xchg_path, envir = env_x); dat_xchg <- env_x$dat; rm(env_x)
  dat_xchg$CCI_Binary <- factor(as.integer(dat_xchg$CCI > 0), levels = c(0, 1))

  env_g <- new.env(parent = emptyenv())
  load(xghc_path, envir = env_g); dat_xghc <- env_g$dat; rm(env_g)
  dat_xghc$CCI_Binary <- factor(as.integer(dat_xghc$CCI > 0), levels = c(0, 1))

  message(sprintf("  XCHG: %d patients | XGHC: %d patients", nrow(dat_xchg), nrow(dat_xghc)))

  # ── Internal fitters (defined locally to avoid polluting the namespace) ─

  .fit_bin <- function(train_dat, outcome_col) {
    td           <- train_dat[, c(PRED_VARS, outcome_col), drop = FALSE]
    names(td)[names(td) == outcome_col] <- "AVAL"
    td$AVAL      <- factor(td$AVAL, levels = c(0, 1))
    fit.m        <- rfsrc(AVAL ~ ., data = td,
                          ntree = rf_params$ntree, nsplit = rf_params$nsplit,
                          importance = rf_params$importance,
                          na.action = rf_params$na.action, seed = rf_params$seed)
    threshold    <- tryCatch(.gmean_threshold(fit.m), error = function(e) 0.5)
    list(fit.m = fit.m, threshold = threshold)
  }

  .fit_surv <- function(train_dat, time_col, event_col) {
    td           <- train_dat[, c(PRED_VARS, time_col, event_col), drop = FALSE]
    names(td)[names(td) == time_col]  <- "AVAL"
    names(td)[names(td) == event_col] <- "EVNT"
    fit.m        <- rfsrc(Surv(AVAL, EVNT) ~ ., data = td,
                          ntree = rf_params$ntree, nsplit = rf_params$nsplit,
                          importance = rf_params$importance,
                          na.action = rf_params$na.action, seed = rf_params$seed)
    list(fit.m = fit.m, threshold = NA_real_)
  }

  .maybe_save <- function(obj, fname) {
    if (storage_mode == "local") {
      path <- file.path(model_dir, fname)
      saveRDS(obj, path)
      message(sprintf("    Saved: %s", path))
    }
  }

  # ── Container for intermediate results ─────────────────────────────────
  res <- list()

  # ── [1/4] Major Complication ───────────────────────────────────────────
  message("\n[1/4] Major Complication...")
  m <- .fit_bin(dat_xchg, "Major.complication")
  res$r_mc_xchg <- predict_binary_risk(m, df)
  .maybe_save(m, "final_major_complication_xchg.rds")
  rm(m); gc(verbose = FALSE)

  m <- .fit_bin(dat_xghc, "Major.complication")
  res$r_mc_xghc <- predict_binary_risk(m, df)
  .maybe_save(m, "final_major_complication_xghc.rds")
  rm(m); gc(verbose = FALSE)

  # ── [2/4] CCI Binary ──────────────────────────────────────────────────
  message("[2/4] CCI Binary...")
  m <- .fit_bin(dat_xchg, "CCI_Binary")
  res$r_cci_xchg <- predict_binary_risk(m, df)
  .maybe_save(m, "final_cci_binary_xchg.rds")
  rm(m); gc(verbose = FALSE)

  m <- .fit_bin(dat_xghc, "CCI_Binary")
  res$r_cci_xghc <- predict_binary_risk(m, df)
  .maybe_save(m, "final_cci_binary_xghc.rds")
  rm(m); gc(verbose = FALSE)

  lbl_x <- as.character(model_labels[["XCHG"]])
  lbl_g <- as.character(model_labels[["XGHC"]])

  # ── [3/4] PFS ─────────────────────────────────────────────────────────
  message("[3/4] PFS...")
  m <- .fit_surv(dat_xchg, "PFS", "PFSEVNT")
  res$pfs_rmst_xchg <- compute_patient_rmst(m, df)
  res$p_pfs_xchg    <- .make_km_plot(m, df, "Progression-Free Survival",
                                      paste0("PFS \u2013 ", lbl_x))
  .maybe_save(m, "final_pfs_xchg.rds")
  rm(m); gc(verbose = FALSE)

  m <- .fit_surv(dat_xghc, "PFS", "PFSEVNT")
  res$pfs_rmst_xghc <- compute_patient_rmst(m, df)
  res$p_pfs_xghc    <- .make_km_plot(m, df, "Progression-Free Survival",
                                      paste0("PFS \u2013 ", lbl_g))
  .maybe_save(m, "final_pfs_xghc.rds")
  rm(m); gc(verbose = FALSE)

  # ── [4/4] OS ──────────────────────────────────────────────────────────
  message("[4/4] OS...")
  m <- .fit_surv(dat_xchg, "OS", "OSEVNT")
  res$os_rmst_xchg <- compute_patient_rmst(m, df)
  res$p_os_xchg    <- .make_km_plot(m, df, "Overall Survival",
                                     paste0("OS  \u2013 ", lbl_x))
  .maybe_save(m, "final_os_xchg.rds")
  rm(m); gc(verbose = FALSE)

  m <- .fit_surv(dat_xghc, "OS", "OSEVNT")
  res$os_rmst_xghc <- compute_patient_rmst(m, df)
  res$p_os_xghc    <- .make_km_plot(m, df, "Overall Survival",
                                     paste0("OS  \u2013 ", lbl_g))
  .maybe_save(m, "final_os_xghc.rds")
  rm(m, dat_xchg, dat_xghc); gc(verbose = FALSE)

  # ── Assemble risk table ────────────────────────────────────────────────
  risk_table <- data.frame(
    Patient     = patient_id,
    Endpoint    = rep(c("Major Complication", "CCI Binary"), each = 2L),
    Model       = rep(c("XCHG", "XGHC"), 2L),
    Probability = c(res$r_mc_xchg$prob[1], res$r_mc_xghc$prob[1],
                    res$r_cci_xchg$prob[1], res$r_cci_xghc$prob[1]),
    Risk_Class  = c(res$r_mc_xchg$class[1], res$r_mc_xghc$class[1],
                    res$r_cci_xchg$class[1], res$r_cci_xghc$class[1]),
    Threshold   = c(res$r_mc_xchg$threshold, res$r_mc_xghc$threshold,
                    res$r_cci_xchg$threshold, res$r_cci_xghc$threshold),
    stringsAsFactors = FALSE
  )
  risk_table$Risk_Label <- ifelse(risk_table$Risk_Class == 1L, "High Risk", "Low Risk")
  risk_table$Preferred_Seq <- NA_character_
  for (ep in c("Major Complication", "CCI Binary")) {
    xp <- risk_table$Probability[risk_table$Endpoint == ep & risk_table$Model == "XCHG"]
    gp <- risk_table$Probability[risk_table$Endpoint == ep & risk_table$Model == "XGHC"]
    ps <- if (is.na(xp)|is.na(gp)) NA_character_ else if (xp < gp) "XCHG" else if (gp < xp) "XGHC" else NA_character_
    risk_table$Preferred_Seq[risk_table$Endpoint == ep] <- ps
  }

  # ── Assemble RMST table ────────────────────────────────────────────────
  rmst_table <- data.frame(
    Patient  = patient_id,
    Endpoint = rep(c("PFS", "OS"), each = 2L),
    Model    = rep(c("XCHG", "XGHC"), 2L),
    RMST_12m = c(res$pfs_rmst_xchg[["RMST_12m"]][1], res$pfs_rmst_xghc[["RMST_12m"]][1],
                 res$os_rmst_xchg[["RMST_12m"]][1],  res$os_rmst_xghc[["RMST_12m"]][1]),
    RMST_36m = c(res$pfs_rmst_xchg[["RMST_36m"]][1], res$pfs_rmst_xghc[["RMST_36m"]][1],
                 res$os_rmst_xchg[["RMST_36m"]][1],  res$os_rmst_xghc[["RMST_36m"]][1]),
    RMST_60m = c(res$pfs_rmst_xchg[["RMST_60m"]][1], res$pfs_rmst_xghc[["RMST_60m"]][1],
                 res$os_rmst_xchg[["RMST_60m"]][1],  res$os_rmst_xghc[["RMST_60m"]][1]),
    stringsAsFactors = FALSE
  )
  rmst_table$Preferred_Seq <- NA_character_
  for (ep in c("PFS", "OS")) {
    ref <- if (ep == "PFS") "RMST_12m" else "RMST_36m"
    xr  <- rmst_table[[ref]][rmst_table$Endpoint == ep & rmst_table$Model == "XCHG"]
    gr  <- rmst_table[[ref]][rmst_table$Endpoint == ep & rmst_table$Model == "XGHC"]
    ps  <- if (is.na(xr)|is.na(gr)) NA_character_ else if (xr > gr) "XCHG" else if (gr > xr) "XGHC" else NA_character_
    rmst_table$Preferred_Seq[rmst_table$Endpoint == ep] <- ps
  }

  # ── Survival panel ─────────────────────────────────────────────────────
  surv_plot <- tryCatch(
    grid.arrange(res$p_pfs_xchg, res$p_pfs_xghc, res$p_os_xchg, res$p_os_xghc,
                 ncol = 2, nrow = 2,
                 top  = "Predicted Patient Survival Curves"),
    error = function(e) { warning(paste("Survival plot failed:", e$message)); NULL }
  )

  # ── Weighted composite score ───────────────────────────────────────────
  weighted_score <- compute_weighted_score(risk_table, rmst_table, weights)

  message(sprintf("\nRecommended sequence: %s  (score XCHG=%.3f, XGHC=%.3f)",
                  weighted_score$Model[weighted_score$Recommended][1],
                  weighted_score$Weighted_Score[weighted_score$Model == "XCHG"],
                  weighted_score$Weighted_Score[weighted_score$Model == "XGHC"]))

  list(
    risk_table     = risk_table,
    rmst_table     = rmst_table,
    surv_plot      = surv_plot,
    weighted_score = weighted_score
  )
}

# ============================================================
# format_prediction_table
#
# Reshapes the output of predict_patient() or
# predict_patient_efficient() into a compact 2×9 wide table
# suitable for printing and export:
#
#         MajorComp_Risk  CCI_HighRisk  PFS_RMST_12m  PFS_RMST_36m  ...
#  XCHG         0.213        0.448          8.71          20.34
#  XGHC         0.287        0.511          7.62          17.89
#
# Binary risk columns  — predicted probabilities (0–1)
# RMST columns         — months of event-free time
# Weighted_Score       — composite score; higher = recommended
# Recommended          — TRUE for the higher-scoring model
#
# @param result  List from predict_patient() or predict_patient_efficient()
# @return data.frame with 2 rows (XCHG, XGHC) and 11 columns
# ============================================================

format_prediction_table <- function(result,
                                    model_labels = c(XCHG = "XCHG", XGHC = "XGHC")) {

  .get <- function(tbl, ep, model, col) {
    v <- tbl[[col]][tbl$Endpoint == ep & tbl$Model == model]
    if (!length(v) || all(is.na(v))) NA_real_ else as.numeric(v[[1]])
  }

  build_row <- function(m) {
    data.frame(
      Model           = as.character(model_labels[[m]]),
      MajorComp_Risk  = round(.get(result$risk_table, "Major Complication", m, "Probability"), 3),
      CCI_HighRisk    = round(.get(result$risk_table, "CCI Binary",          m, "Probability"), 3),
      PFS_RMST_12m    = round(.get(result$rmst_table, "PFS", m, "RMST_12m"), 2),
      PFS_RMST_36m    = round(.get(result$rmst_table, "PFS", m, "RMST_36m"), 2),
      PFS_RMST_60m    = round(.get(result$rmst_table, "PFS", m, "RMST_60m"), 2),
      OS_RMST_12m     = round(.get(result$rmst_table, "OS",  m, "RMST_12m"), 2),
      OS_RMST_36m     = round(.get(result$rmst_table, "OS",  m, "RMST_36m"), 2),
      OS_RMST_60m     = round(.get(result$rmst_table, "OS",  m, "RMST_60m"), 2),
      Weighted_Score  = round(result$weighted_score$Weighted_Score[result$weighted_score$Model == m], 3),
      Recommended     = result$weighted_score$Recommended[result$weighted_score$Model == m],
      stringsAsFactors = FALSE
    )
  }

  tbl          <- rbind(build_row("XCHG"), build_row("XGHC"))
  rownames(tbl) <- tbl$Model
  tbl
}
