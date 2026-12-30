###############################################
# CRLM Surgical Sequence Recommendation System
# Shiny Application — Memory Mode
#
# This is a fully self-contained deployment package.
# No pre-trained model files are required.
# For each Prediction request the app trains 8 Random
# Forest models fresh from the included training data,
# generates predictions, then discards the models.
#
# ⚠ Computation time: ~5–15 min per prediction
#   depending on ntree and server CPU speed.
#   Reduce RF_NTREE below for faster (less precise) results.
#
# Directory structure (all files must stay here):
#   app.R                  ← this file
#   predict_functions.R    ← helper functions
#   data/
#     clean_data_xchg.rdata ← XCHG cohort training data
#     clean_data_xghc.rdata ← XGHC cohort training data
#   www/
#     style.css             ← UI styles
#
# Run locally :  shiny::runApp("prediction/shiny_app")
# Publish     :  Open app.R in RStudio → click Publish (🔵)
###############################################

# ── Required packages ─────────────────────────────────────────────────────────
library(shiny)
library(dplyr)          # also re-exports %>%
library(ggplot2)
library(gridExtra)
library(randomForestSRC)
library(DT)
library(grid)

# ── Source prediction functions (same directory) ──────────────────────────────
source("predict_functions.R")

`%||%` <- function(a, b) if (!is.null(a) && !is.na(a)) a else b

# ── Global configuration ──────────────────────────────────────────────────────

# Human-readable labels for each surgical sequence
model_labels <- c(
  XCHG = "Bowel-first",
  XGHC = "Liver-first"
)

# Default composite score weights (sum to 1; doctor can adjust in the UI)
W_DEFAULT <- WEIGHTS

# Random Forest parameters — reduce RF_NTREE for faster but less precise results
RF_NTREE  <- 1000    # trees per forest (1000 recommended; 200–500 for quick testing)
RF_NSPLIT <- 3       # random splits per node

rf_params <- list(
  ntree      = RF_NTREE,
  nsplit     = RF_NSPLIT,
  importance = TRUE,
  na.action  = "na.impute",
  seed       = 1233
)

# ── Mode switch ───────────────────────────────────────────────────────────────
# Change STORAGE_MODE to switch between the two operating modes.
# Everything else (UI, server logic) adapts automatically.
#
#   "local"  → pre-trained model .rds files are loaded once at startup.
#              Fast predictions (seconds).  Requires 8 final_*.rds files in
#              shiny_app/model/.  Run prediction/train_final_models.R first,
#              then copy files with prediction/prepare_shiny_app.R.
#
#   "memory" → models are trained fresh for every Predict click.
#              No model files needed; only data/ files required.
#              Slower: ~2–3 min per prediction.
#
STORAGE_MODE <- "memory"   # ← only line to change: "local" or "memory"

MODEL_DIR <- "./model"   # used in local mode
DATA_DIR  <- "./data"    # used in memory mode

# ── Startup: load models (local) or verify data (memory) ─────────────────────
if (STORAGE_MODE == "local") {
  models <- tryCatch({
    cat("[INFO] Loading pre-trained models from ./model/ ...\n")
    m <- load_prediction_models(MODEL_DIR)
    cat("[INFO] All models loaded successfully.\n")
    m
  }, error = function(e) {
    message("[ERROR] Could not load models: ", e$message)
    NULL
  })
  ready_ok  <- !is.null(models)
  ready_msg <- if (!ready_ok) paste(
    "Model files not found in shiny_app/model/.",
    "Copy the 8 final_*.rds files there and restart the app."
  ) else NULL
} else {
  models    <- NULL
  ready_ok  <- file.exists(file.path(DATA_DIR, "clean_data_xchg.rdata")) &&
               file.exists(file.path(DATA_DIR, "clean_data_xghc.rdata"))
  ready_msg <- if (!ready_ok) paste(
    "Training data not found in data/.",
    "Expected: clean_data_xchg.rdata and clean_data_xghc.rdata."
  ) else NULL
}

if (!is.null(ready_msg)) message("[ERROR] ", ready_msg)

# ── Default predictor values (from patient_input.R representative case) ───────
D <- list(
  # Numeric
  Age            = 62,
  BMI            = 23.8,
  Liver.number   = 2,
  Liver.size     = 3.5,
  CEA            = 8.4,
  Blood.loss     = 250,
  Operation.time = 210,
  # Factor (stored as character; converted before prediction)
  Comorbidity                = "1",
  ASA                        = "2",
  Sex                        = "1",
  NAC                        = "1",
  Colon                      = "1",
  Right.colon                = "0",
  R0                         = "1",
  RFA                        = "0",
  KRAS                       = "1",
  Alllapo                    = "0",
  Bilor                      = "0",
  Differatiation             = "2",
  T.stage                    = "3",
  N.stage                    = "2",
  Extra.metastases           = "0",
  Postoperative.chemotherapy = "1",
  Major.liver.resection      = "0",
  Transfusion                = "0"
)

YN <- c("No" = "0", "Yes" = "1")

# ── UI ────────────────────────────────────────────────────────────────────────
ui <- fluidPage(
  tags$head(
    tags$link(rel = "stylesheet", type = "text/css", href = "style.css")
  ),

  # ── App header ──────────────────────────────────────────────────────────────
  div(class = "app-header",
    div(class = "app-title-main",
        "Simultaneous Resection for Colorectal Liver Metastases"),
    div(class = "app-title-sub",
        "Surgical Sequence Recommendation System \n (Predictions generated by this tool are intended for research use only)")
  ),

  sidebarLayout(

    # ── Left panel: predictor inputs ─────────────────────────────────────────
    sidebarPanel(
      width = 4,
      style = "overflow-y: auto; max-height: calc(100vh - 100px);",

      # Action buttons
      div(class = "btn-row",
        actionButton("predict_btn", "\u25b6  Predict",
                     class = "btn btn-predict"),
        actionButton("reset_btn",   "\u21ba  Reset",
                     class = "btn btn-reset-custom")
      ),

      hr(style = "margin: 10px 0;"),

      # ── Continuous variables ──────────────────────────────────────────────
      div(class = "section-label", "Continuous Variables"),

      numericInput("Age",
                   label = tags$span(class = "input-label", "Age (years)"),
                   value = D$Age, min = 18, max = 100, step = 1),
      numericInput("BMI",
                   label = tags$span(class = "input-label", "BMI (kg/m\u00b2)"),
                   value = D$BMI, min = 10, max = 60, step = 0.1),
      numericInput("Liver.number",
                   label = tags$span(class = "input-label", "No. of liver metastases"),
                   value = D$Liver.number, min = 1, max = 50, step = 1),
      numericInput("Liver.size",
                   label = tags$span(class = "input-label", "Max metastasis diameter (cm)"),
                   value = D$Liver.size, min = 0.1, max = 30, step = 0.1),
      numericInput("CEA",
                   label = tags$span(class = "input-label", "Pre-op CEA (ng/mL)"),
                   value = D$CEA, min = 0.1, max = 5000, step = 0.1),
      numericInput("Blood.loss",
                   label = tags$span(class = "input-label", "Intraop blood loss (mL)"),
                   value = D$Blood.loss, min = 0, max = 10000, step = 10),
      numericInput("Operation.time",
                   label = tags$span(class = "input-label", "Operation duration (min)"),
                   value = D$Operation.time, min = 30, max = 720, step = 5),

      # ── Categorical variables ─────────────────────────────────────────────
      div(class = "section-label", "Categorical Variables"),

      selectInput("Sex",
                  label = tags$span(class = "input-label", "Sex"),
                  choices = c("Male" = "1", "Female" = "2"),
                  selected = D$Sex),
      selectInput("Comorbidity",
                  label = tags$span(class = "input-label", "Comorbidity"),
                  choices = c("None (0)" = "0", "Yes (1)" = "1"),
                  selected = D$Comorbidity),
      selectInput("ASA",
                  label = tags$span(class = "input-label", "ASA physical status"),
                  choices = c("I \u2013 Healthy"                    = "1",
                              "II \u2013 Mild systemic disease"      = "2",
                              "III \u2013 Severe systemic disease"   = "3",
                              "IV \u2013 Life-threatening disease"   = "4"),
                  selected = D$ASA),
      selectInput("Colon",
                  label = tags$span(class = "input-label", "Primary tumour site"),
                  choices = c("Rectum" = "0", "Colon" = "1"),
                  selected = D$Colon),
      selectInput("Right.colon",
                  label = tags$span(class = "input-label", "Right-sided colon tumour"),
                  choices = YN, selected = D$Right.colon),
      selectInput("Differatiation",
                  label = tags$span(class = "input-label", "Tumour differentiation"),
                  choices = c("Well (1)" = "1", "Moderate (2)" = "2",
                              "Poor / Undifferentiated (3)" = "3"),
                  selected = D$Differatiation),
      selectInput("T.stage",
                  label = tags$span(class = "input-label", "Primary T-stage (pathological)"),
                  choices = c("T1" = "1", "T2" = "2", "T3" = "3", "T4" = "4"),
                  selected = D$T.stage),
      selectInput("N.stage",
                  label = tags$span(class = "input-label", "Regional N-stage"),
                  choices = c("N0" = "0", "N1" = "1", "N2" = "2"),
                  selected = D$N.stage),
      selectInput("KRAS",
                  label = tags$span(class = "input-label", "KRAS mutation status"),
                  choices = c("Wild-type" = "0", "Mutant" = "1"),
                  selected = D$KRAS),
      selectInput("Extra.metastases",
                  label = tags$span(class = "input-label",
                                    "Extrahepatic metastases at surgery"),
                  choices = YN, selected = D$Extra.metastases),
      selectInput("NAC",
                  label = tags$span(class = "input-label", "Neoadjuvant chemotherapy"),
                  choices = YN, selected = D$NAC),
      selectInput("Postoperative.chemotherapy",
                  label = tags$span(class = "input-label", "Adjuvant chemotherapy planned"),
                  choices = YN, selected = D$Postoperative.chemotherapy),
      selectInput("R0",
                  label = tags$span(class = "input-label", "Hepatic resection margin"),
                  choices = c("R1 / R2 (positive)" = "0", "R0 (clear margin)" = "1"),
                  selected = D$R0),
      selectInput("Major.liver.resection",
                  label = tags$span(class = "input-label",
                                    "Major liver resection (\u22653 segments)"),
                  choices = YN, selected = D$Major.liver.resection),
      selectInput("RFA",
                  label = tags$span(class = "input-label", "Radiofrequency ablation in operation"),
                  choices = YN, selected = D$RFA),
      selectInput("Alllapo",
                  label = tags$span(class = "input-label", "All-laparoscopic approach"),
                  choices = YN, selected = D$Alllapo),
      selectInput("Bilor",
                  label = tags$span(class = "input-label", "Biliary liver distribution"),
                  choices = YN, selected = D$Bilor),
      selectInput("Transfusion",
                  label = tags$span(class = "input-label", "Periop blood transfusion"),
                  choices = YN, selected = D$Transfusion),

      # ── Composite score weights ───────────────────────────────────────────
      div(class = "section-label", "Composite Score Weights"),
      div(class = "weight-hint",
          "Enter any positive values — they are automatically normalised to sum\u00a0to\u00a01."),
      div(class = "weight-grid",
        div(class = "weight-item",
            tags$span(class = "input-label", "Major Complication"),
            numericInput("w_mc",  NULL, value = W_DEFAULT["major_comp"],
                         min = 0, max = 100, step = 0.01)),
        div(class = "weight-item",
            tags$span(class = "input-label", "CCI High Risk"),
            numericInput("w_cci", NULL, value = W_DEFAULT["cci_binary"],
                         min = 0, max = 100, step = 0.01)),
        div(class = "weight-item",
            tags$span(class = "input-label", "PFS"),
            numericInput("w_pfs", NULL, value = W_DEFAULT["pfs_36m"],
                         min = 0, max = 100, step = 0.01)),
        div(class = "weight-item",
            tags$span(class = "input-label", "OS"),
            numericInput("w_os",  NULL, value = W_DEFAULT["os_36m"],
                         min = 0, max = 100, step = 0.01))
      ),
      uiOutput("weight_preview")
    ),

    # ── Right panel: outputs ──────────────────────────────────────────────────
    mainPanel(
      width = 8,

      # Placeholder / status before first prediction
      uiOutput("status_panel"),

      # Recommendation banner (visible after first prediction)
      uiOutput("rec_banner"),

      # Summary table
      conditionalPanel(
        condition = "output.table_ready",
        div(class = "output-section-title", "Prediction Summary"),
        DT::dataTableOutput("pred_table"),
        div(class = "weights-note", uiOutput("weights_note")),
        div(style = "height: 24px;")
      ),

      # Survival curves
      conditionalPanel(
        condition = "output.table_ready",
        div(class = "output-section-title", "Predicted Patient Survival Curves"),
        plotOutput("surv_plot", height = "600px")
      )
    )
  )
)

# ── Server ────────────────────────────────────────────────────────────────────
server <- function(input, output, session) {

  # ── Build patient data.frame from UI inputs ─────────────────────────────────
  build_patient_df <- function() {
    data.frame(
      Age              = as.numeric(input$Age),
      BMI              = as.numeric(input$BMI),
      Liver.number     = as.numeric(input$Liver.number),
      Liver.size       = as.numeric(input$Liver.size),
      CEA              = as.numeric(input$CEA),
      Blood.loss       = as.numeric(input$Blood.loss),
      Operation.time   = as.numeric(input$Operation.time),
      Comorbidity      = factor(input$Comorbidity,  levels = c("0","1","2")),
      ASA              = factor(input$ASA,           levels = c("1","2","3","4")),
      Sex              = factor(input$Sex,            levels = c("1","2")),
      NAC              = factor(input$NAC,            levels = c("0","1")),
      Colon            = factor(input$Colon,          levels = c("0","1")),
      Right.colon      = factor(input$Right.colon,    levels = c("0","1")),
      R0               = factor(input$R0,             levels = c("0","1")),
      RFA              = factor(input$RFA,            levels = c("0","1")),
      KRAS             = factor(input$KRAS,           levels = c("0","1")),
      Alllapo          = factor(input$Alllapo,        levels = c("0","1")),
      Bilor            = factor(input$Bilor,          levels = c("0","1")),
      Differatiation   = factor(input$Differatiation, levels = c("1","2","3")),
      T.stage          = factor(input$T.stage,        levels = c("1","2","3","4")),
      N.stage          = factor(input$N.stage,        levels = c("0","1","2")),
      Extra.metastases = factor(input$Extra.metastases,
                                levels = c("0","1")),
      Postoperative.chemotherapy = factor(input$Postoperative.chemotherapy,
                                          levels = c("0","1")),
      Major.liver.resection      = factor(input$Major.liver.resection,
                                          levels = c("0","1")),
      Transfusion                = factor(input$Transfusion, levels = c("0","1")),
      stringsAsFactors = FALSE
    )
  }

  # ── Reactive state ──────────────────────────────────────────────────────────
  result_store  <- reactiveVal(NULL)   # stores completed prediction result
  weights_used  <- reactiveVal(W_DEFAULT)  # weights actually used for last prediction

  # ── Normalize weights entered by doctor ─────────────────────────────────────
  # Returns a named vector summing to 1; falls back to defaults if all zero.
  norm_weights <- reactive({
    raw <- c(
      major_comp = max(0, input$w_mc  %||% W_DEFAULT["major_comp"]),
      cci_binary = max(0, input$w_cci %||% W_DEFAULT["cci_binary"]),
      pfs_36m    = max(0, input$w_pfs %||% W_DEFAULT["pfs_36m"]),
      os_36m     = max(0, input$w_os  %||% W_DEFAULT["os_36m"])
    )
    s <- sum(raw)
    if (s == 0) W_DEFAULT else raw / s
  })

  # ── Live weight preview shown in sidebar ─────────────────────────────────────
  output$weight_preview <- renderUI({
    nw <- norm_weights()
    div(class = "weight-preview",
        HTML(sprintf(
          "Normalised\u00a0\u2192 MC\u00a0=\u00a0<b>%.2f</b> &nbsp; CCI\u00a0=\u00a0<b>%.2f</b> &nbsp; PFS\u00a0=\u00a0<b>%.2f</b> &nbsp; OS\u00a0=\u00a0<b>%.2f</b>",
          nw["major_comp"], nw["cci_binary"], nw["pfs_36m"], nw["os_36m"]
        ))
    )
  })

  # ── Status / prompt panel ───────────────────────────────────────────────────
  output$status_panel <- renderUI({
    if (!ready_ok) {
      div(class = "alert alert-danger", style = "margin: 20px 0;",
        tags$b("Setup error: "), ready_msg
      )
    } else if (is.null(result_store()) && input$predict_btn == 0) {
      div(class = "initial-prompt",
        div(class = "prompt-icon", "\U0001f3e5"),
        div(class = "prompt-text",
          "Enter patient parameters in the left panel",
          br(),
          tags$span(style = "font-size:14px; color:#888;",
            "then click ", tags$b("Predict"), " to generate recommendations.")
        )
      )
    }
  })

  # ── Trigger prediction on button click ─────────────────────────────────────
  observeEvent(input$predict_btn, {
    validate(need(ready_ok, if (!is.null(ready_msg)) ready_msg else "App not ready."))

    result_store(NULL)
    df <- isolate(build_patient_df())
    nw <- isolate(norm_weights())
    weights_used(nw)

    # Notification text differs by mode: local is fast, memory needs a long wait warning
    notif_detail <- if (STORAGE_MODE == "local")
      "<span style='color:#888;font-size:12px;'>Applying pre-trained models\u2026</span>"
    else
      "<span style='color:#888;font-size:12px;'>Estimated time: 2\u20133 min. Please do not close this tab.</span>"

    notif_id <- showNotification(
      HTML(paste0("<b>Predicting for all outcomes\u2026</b><br>", notif_detail)),
      duration    = NULL,
      closeButton = FALSE,
      type        = "message"
    )

    res <- tryCatch(
      if (STORAGE_MODE == "local") {
        predict_patient(
          models       = models,
          patient_df   = df,
          patient_id   = "Patient",
          weights      = nw,
          model_labels = model_labels
        )
      } else {
        predict_patient_efficient(
          patient_df   = df,
          data_dir     = DATA_DIR,
          storage_mode = "memory",
          weights      = nw,
          model_labels = model_labels,
          rf_params    = rf_params,
          patient_id   = "Patient"
        )
      },
      error = function(e) {
        showNotification(paste("Prediction failed:", e$message),
                         type = "error", duration = 15)
        NULL
      }
    )

    removeNotification(notif_id)
    result_store(res)
  })

  # ── Sentinel for conditionalPanel ───────────────────────────────────────────
  output$table_ready <- reactive(!is.null(result_store()))
  outputOptions(output, "table_ready", suspendWhenHidden = FALSE)

  # ── Recommendation banner ───────────────────────────────────────────────────
  output$rec_banner <- renderUI({
    req(result_store())
    ws       <- result_store()$weighted_score
    rec_raw  <- ws$Model[ws$Recommended]
    rec_lbl  <- model_labels[[rec_raw]]
    nrec_raw <- setdiff(c("XCHG","XGHC"), rec_raw)
    nrec_lbl <- model_labels[[nrec_raw]]

    rec_score  <- round(ws$Weighted_Score[ws$Model == rec_raw],  3)
    nrec_score <- round(ws$Weighted_Score[ws$Model == nrec_raw], 3)

    div(class = "recommendation-panel",
      div(class = "rec-left",
        div(class = "rec-label", "Recommended Surgical Sequence"),
        div(class = "rec-badge",
            rec_lbl,
            tags$span(class = "rec-score",
                      sprintf("(score\u00a0%.3f)", rec_score)))
      ),
      div(class = "rec-right",
        div(class = "rec-alt-label", "Alternative"),
        div(class = "rec-alt-value",
            nrec_lbl,
            tags$span(class = "rec-alt-score",
                      sprintf("(score\u00a0%.3f)", nrec_score)))
      )
    )
  })

  # ── Prediction table ────────────────────────────────────────────────────────
  output$pred_table <- DT::renderDataTable({
    req(result_store())
    pt        <- format_prediction_table(result_store(), model_labels)
    rec_label <- pt$Model[pt$Recommended]

    display <- data.frame(
      "Surgical Sequence" = pt$Model,
      "Major Comp. Risk"  = paste0(sprintf("%.2f", pt$MajorComp_Risk * 100), "%"),
      "CCI High Risk"     = paste0(sprintf("%.2f", pt$CCI_HighRisk   * 100), "%"),
      "PFS RMST 12m"      = sprintf("%.1f", pt$PFS_RMST_12m),
      "PFS RMST 36m"      = sprintf("%.1f", pt$PFS_RMST_36m),
      "PFS RMST 60m"      = sprintf("%.1f", pt$PFS_RMST_60m),
      "OS RMST 12m"       = sprintf("%.1f", pt$OS_RMST_12m),
      "OS RMST 36m"       = sprintf("%.1f", pt$OS_RMST_36m),
      "OS RMST 60m"       = sprintf("%.1f", pt$OS_RMST_60m),
      "Weighted Score"    = sprintf("%.3f", pt$Weighted_Score),
      check.names  = FALSE,
      stringsAsFactors = FALSE
    )

    DT::datatable(
      display,
      rownames = FALSE,
      class    = "compact cell-border",
      options  = list(
        dom        = "t",
        ordering   = FALSE,
        pageLength = 2,
        initComplete = DT::JS(
          "function(settings, json) {",
          "  $(this.api().table().header()).css({",
          "    'background-color':'#1e3a5f',",
          "    'color':'white',",
          "    'font-size':'13px'",
          "  });",
          "}"
        )
      )
    ) %>%
      DT::formatStyle(
        columns         = "Surgical Sequence",
        target          = "row",
        backgroundColor = DT::styleEqual(rec_label, "#dbeafe"),
        fontWeight      = DT::styleEqual(rec_label, "bold"),
        color           = DT::styleEqual(rec_label, "#1e3a5f")
      )
  }, server = FALSE)

  # ── Weighted score footnote ─────────────────────────────────────────────────
  output$weights_note <- renderUI({
    req(result_store())
    nw <- weights_used()
    tagList(
      HTML(sprintf(
        "Weights used: Major Comp\u00a0=\u00a0<b>%.2f</b>, CCI\u00a0=\u00a0<b>%.2f</b>, PFS\u00a0=\u00a0<b>%.2f</b>, OS\u00a0=\u00a0<b>%.2f</b>.",
        nw["major_comp"], nw["cci_binary"], nw["pfs_36m"], nw["os_36m"]
      )),
      tags$br(),
      "The displayed values are point estimates, and small score differences should not be interpreted as a clear preference for either sequence."
    )
  })

  # ── Survival curves ─────────────────────────────────────────────────────────
  output$surv_plot <- renderPlot({
    req(result_store())
    sp <- result_store()$surv_plot
    if (!is.null(sp)) {
      grid::grid.newpage()
      grid::grid.draw(sp)
    } else {
      plot.new()
      text(0.5, 0.5, "Survival plot unavailable", cex = 1.4, col = "grey50")
    }
  }, res = 110)

  # ── Reset button ────────────────────────────────────────────────────────────
  observeEvent(input$reset_btn, {
    result_store(NULL)
    updateNumericInput(session, "Age",                        value = D$Age)
    updateNumericInput(session, "BMI",                        value = D$BMI)
    updateNumericInput(session, "Liver.number",               value = D$Liver.number)
    updateNumericInput(session, "Liver.size",                 value = D$Liver.size)
    updateNumericInput(session, "CEA",                        value = D$CEA)
    updateNumericInput(session, "Blood.loss",                 value = D$Blood.loss)
    updateNumericInput(session, "Operation.time",             value = D$Operation.time)
    updateSelectInput(session,  "Sex",                        selected = D$Sex)
    updateSelectInput(session,  "Comorbidity",                selected = D$Comorbidity)
    updateSelectInput(session,  "ASA",                        selected = D$ASA)
    updateSelectInput(session,  "Colon",                      selected = D$Colon)
    updateSelectInput(session,  "Right.colon",                selected = D$Right.colon)
    updateSelectInput(session,  "Differatiation",             selected = D$Differatiation)
    updateSelectInput(session,  "T.stage",                    selected = D$T.stage)
    updateSelectInput(session,  "N.stage",                    selected = D$N.stage)
    updateSelectInput(session,  "KRAS",                       selected = D$KRAS)
    updateSelectInput(session,  "Extra.metastases",           selected = D$Extra.metastases)
    updateSelectInput(session,  "NAC",                        selected = D$NAC)
    updateSelectInput(session,  "Postoperative.chemotherapy", selected = D$Postoperative.chemotherapy)
    updateSelectInput(session,  "R0",                         selected = D$R0)
    updateSelectInput(session,  "Major.liver.resection",      selected = D$Major.liver.resection)
    updateSelectInput(session,  "RFA",                        selected = D$RFA)
    updateSelectInput(session,  "Alllapo",                    selected = D$Alllapo)
    updateSelectInput(session,  "Bilor",                      selected = D$Bilor)
    updateSelectInput(session,  "Transfusion",                selected = D$Transfusion)
    updateNumericInput(session, "w_mc",  value = W_DEFAULT["major_comp"])
    updateNumericInput(session, "w_cci", value = W_DEFAULT["cci_binary"])
    updateNumericInput(session, "w_pfs", value = W_DEFAULT["pfs_36m"])
    updateNumericInput(session, "w_os",  value = W_DEFAULT["os_36m"])
  })
}

# ── Launch ────────────────────────────────────────────────────────────────────
shinyApp(ui, server)
