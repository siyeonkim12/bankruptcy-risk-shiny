# ===================================================================
# 기업 부도 위험 예측 시스템 (Portfolio Demo)
# ===================================================================
# 실제 프로젝트 데이터는 비공개이므로, 이 저장소의 model/ 폴더에는
# 합성(가상) 데이터로 학습한 데모 모델만 들어 있습니다.
#   - 모델 생성:  Rscript scripts/make_demo_models.R
#   - 앱 실행:    shiny::runApp()
# ===================================================================

# -------------------------------------------------------------------
# 1. 라이브러리
# -------------------------------------------------------------------
library(shiny)
library(dplyr)
library(tidyr)
library(tibble)
library(tidymodels)
library(themis)
library(yardstick)
library(ranger); library(discrim); library(MASS); library(xgboost); library(kernlab); library(kknn)
library(mgcv); library(survival)

# -------------------------------------------------------------------
# 2. 색상 팔레트 (Shades of Green)
# -------------------------------------------------------------------
pal <- c(
  mint      = "#E6F4EA", sage   = "#C6D8C1", pistachio = "#A8C19A",
  olive     = "#809B6E", moss   = "#5E7F52", forest    = "#2E5E3E",
  pine      = "#1F4A33", emerald = "#0F6B4F", bottle   = "#083B2E",
  dark      = "#04261B"
)

# -------------------------------------------------------------------
# 3. 모델 및 데이터 로드
# -------------------------------------------------------------------
model_dir <- "model"

glm_model <- gam_model <- cox_model <- NULL
median_values <- factor_levels <- drop_cols_ml <- NULL
ml_models <- ml_thresholds <- NULL
default_vals <- list()

load_rds <- function(f) {
  tryCatch(readRDS(file.path(model_dir, f)),
           error = function(e) { message("[로드 실패] ", f, ": ", e$message); NULL })
}

suppressWarnings({
  glm_model     <- load_rds("glm.rds")
  gam_model     <- load_rds("gam.rds")
  cox_model     <- load_rds("cox.rds")
  median_values <- load_rds("my_median_values.rds")
  factor_levels <- load_rds("my_factor_levels.rds")
  drop_cols_ml  <- load_rds("drop_cols.rds")
  ml_pack       <- load_rds("final_models.rds")
  default_vals  <- load_rds("default_values.rds")
})
if (!is.null(ml_pack)) { ml_models <- ml_pack$models; ml_thresholds <- ml_pack$thresholds }
if (is.null(default_vals)) default_vals <- list()

get_def <- function(var_name) {
  val <- default_vals[[tolower(var_name)]]
  if (!is.null(val)) round(as.numeric(val), 1) else 0
}

# -------------------------------------------------------------------
# 4. 전처리 함수 (R/preprocess.R)
# -------------------------------------------------------------------
source("R/preprocess.R", local = TRUE)

# -------------------------------------------------------------------
# 5. 입력 변수 정의
# -------------------------------------------------------------------
var_labels <- c(
  x1 = "총자본투자효율",        x2 = "매출채권증가율",         x3 = "재고자산증가율",
  x4 = "경영자본순이익율",      x5 = "금융비용/총부채비율",     x6 = "금융비용/총비용비율",
  x7 = "자기자본순이익율",      x8 = "자본금순이익율",         x9 = "총자본경상이익율",
  x10 = "총자본순이익률",       x11 = "총자본영업이익률",       x12 = "총자산사업이익률",
  x13 = "고정부채/순운전자본비율", x14 = "고정부채비율",         x15 = "고정비율",
  x16 = "부채비율",            x17 = "부채총계/자산총계비율",   x18 = "순부채/총자산비율",
  x19 = "유동부채비율",         x20 = "유동비율",              x21 = "유보액/총자산비율",
  x22 = "자기자본비율",         x23 = "차입금의존도",           x24 = "고정자산/차입금비율",
  x25 = "차입금/자기자본비율",   x26 = "고정재무비보상배율",      x27 = "총차입금/(총차입금+자기자본)",
  x28 = "총CF/차입금비율",      x29 = "CF/차입금비율",          x30 = "순운전자본/총자본비율",
  x31 = "유동부채구성비율",      x32 = "현금비율",              x33 = "경영자본회전율",
  x34 = "고정자산회전율",       x35 = "매입채무회전율",          x36 = "매출채권회전율",
  x37 = "자기자본회전율",       x38 = "자본금회전율",           x39 = "재고자산회전율",
  x40 = "총자본회전율",         x41 = "로그매출액",             x42 = "로그자산"
)

num_field <- function(id) {
  div(class = "field",
      numericInput(id,
                   label = tagList(span(class = "vcode", toupper(id)), span(class = "vname", var_labels[[id]])),
                   value = get_def(id)))
}

field_group <- function(title, ids, extra = NULL) {
  div(class = "fgroup",
      div(class = "fgroup-title", title),
      div(class = "field-grid", lapply(ids, num_field), extra))
}

lvl <- function(v) if (!is.null(factor_levels[[v]])) factor_levels[[v]] else "NA"

# -------------------------------------------------------------------
# 6. CSS
# -------------------------------------------------------------------
app_css <- sprintf("
@import url('https://hangeul.pstatic.net/hangeul_static/css/nanum-barun-gothic.css');

:root{
  --mint:%s; --sage:%s; --pistachio:%s; --olive:%s; --moss:%s;
  --forest:%s; --pine:%s; --emerald:%s; --bottle:%s; --dark:%s;
  --paper:#F4F7F1; --line:#DCE6D7; --ink:#0E2A1F; --muted:#5B7266;
  --risk:#B4533A; --risk-bg:#F6E4DD;
}
*{box-sizing:border-box}
body{background:var(--paper); color:var(--ink);
     font-family:'NanumBarunGothic','나눔바른고딕',-apple-system,sans-serif; letter-spacing:-0.01em}
.container-fluid{padding:0}

/* ---------- Hero ---------- */
.hero{background:linear-gradient(135deg,var(--dark) 0%%,var(--bottle) 55%%,var(--pine) 100%%);
      color:var(--mint); padding:44px 6vw 70px; position:relative; overflow:hidden}
.hero:after{content:''; position:absolute; right:-120px; top:-120px; width:420px; height:420px;
      border-radius:50%%; background:radial-gradient(circle,rgba(168,193,154,.18),transparent 70%%)}
.hero .eyebrow{font-size:.78em; letter-spacing:.32em; color:var(--pistachio);
      text-transform:uppercase; font-weight:600}
.hero h1{font-weight:700; font-size:2.6em; margin:10px 0 8px; color:#fff; letter-spacing:-.03em}
.hero p{color:var(--sage); font-size:1.02em; margin:0; max-width:640px}
.demo-tag{display:inline-block; margin-left:10px; padding:3px 10px; border-radius:20px; background:rgba(168,193,154,.2); color:var(--mint); font-size:.95em; letter-spacing:.15em; border:1px solid rgba(198,216,193,.4)}
.demo-note{margin-top:10px !important; font-size:.85em !important; color:var(--pistachio) !important}
.swatches{display:flex; gap:6px; margin-top:22px}
.swatches span{width:28px; height:8px; border-radius:4px}

/* ---------- Layout ---------- */
.main{padding:0 6vw 60px; margin-top:-40px; position:relative; z-index:2}
.card{background:#fff; border-radius:18px; border:1px solid var(--line);
      box-shadow:0 10px 30px rgba(4,38,27,.07); padding:26px 28px; margin-bottom:24px}
.card-title{display:flex; align-items:center; gap:10px; font-weight:700; font-size:1.15em;
      color:var(--dark); margin:0 0 18px}
.card-title .dot{width:10px; height:10px; border-radius:50%%; background:var(--emerald)}

/* ---------- Tabs (pills) ---------- */
.nav-pills{display:flex; flex-wrap:wrap; gap:8px; background:var(--mint); padding:6px;
      border-radius:14px; margin-bottom:22px; border:none}
.nav-pills>li{float:none; margin:0}
.nav-pills>li>a{border-radius:10px; color:var(--forest); font-weight:600; padding:10px 16px;
      background:transparent; transition:all .15s}
.nav-pills>li>a:hover{background:var(--sage); color:var(--dark)}
.nav-pills>li.active>a,.nav-pills>li.active>a:hover,.nav-pills>li.active>a:focus{
      background:var(--pine); color:#fff; box-shadow:0 4px 12px rgba(31,74,51,.3)}

/* ---------- Fields ---------- */
.fgroup{margin-bottom:18px}
.fgroup-title{font-size:.82em; font-weight:700; color:var(--moss); letter-spacing:.08em;
      text-transform:uppercase; margin-bottom:10px; padding-left:10px; border-left:3px solid var(--olive)}
.field-grid{display:grid; grid-template-columns:repeat(auto-fill,minmax(210px,1fr)); gap:4px 16px}
.field .form-group{margin-bottom:10px; width:100%% !important}
.field label{display:flex; align-items:center; gap:7px; font-weight:500; font-size:.88em;
      color:var(--ink); margin-bottom:5px}
.vcode{font-size:.78em; font-weight:700; color:var(--emerald);
      background:var(--mint); padding:2px 7px; border-radius:6px}
.vname{white-space:nowrap; overflow:hidden; text-overflow:ellipsis}
.form-control{border:1.5px solid var(--line); border-radius:10px; height:40px; box-shadow:none;
      font-size:.95em; color:var(--ink); background:#FBFDFA}
.form-control:focus{border-color:var(--emerald); box-shadow:0 0 0 3px rgba(15,107,79,.15); background:#fff}
.selectize-input{border:1.5px solid var(--line) !important; border-radius:10px !important;
      min-height:40px; padding:9px 12px !important; box-shadow:none !important; background:#FBFDFA !important}
.selectize-input.focus{border-color:var(--emerald) !important}
.selectize-dropdown .active{background:var(--mint) !important; color:var(--dark) !important}

/* ---------- Buttons ---------- */
.btn-row{display:flex; gap:12px; margin-top:8px}
.btn-go{flex:1; background:var(--emerald) !important; border:none !important; color:#fff !important;
      font-weight:700; font-size:1.08em; height:54px; border-radius:14px;
      box-shadow:0 8px 20px rgba(15,107,79,.3); transition:all .15s}
.btn-go:hover{background:var(--pine) !important; transform:translateY(-2px)}
.btn-reset{background:#fff !important; border:1.5px solid var(--sage) !important; color:var(--forest) !important;
      font-weight:600; height:54px; border-radius:14px; padding:0 22px}
.btn-reset:hover{background:var(--mint) !important}

/* ---------- Result panel ---------- */
.sticky{position:sticky; top:20px}
.empty{text-align:center; color:var(--muted); padding:40px 10px}
.empty .leaf{font-size:2.4em; margin-bottom:10px; color:var(--olive)}

.verdict{border-radius:16px; padding:24px; color:#fff; display:flex; align-items:center; gap:22px; margin-bottom:22px}
.verdict.safe{background:linear-gradient(135deg,var(--emerald),var(--forest))}
.verdict.warn{background:linear-gradient(135deg,var(--olive),var(--moss))}
.verdict.risk{background:linear-gradient(135deg,var(--bottle),var(--dark)); border-left:6px solid var(--risk)}
.ring{width:96px; height:96px; border-radius:50%%; display:grid; place-items:center; flex-shrink:0}
.ring-inner{width:74px; height:74px; border-radius:50%%; background:rgba(4,38,27,.85);
      display:grid; place-items:center; text-align:center; line-height:1.05}
.ring-inner b{font-size:1.6em}
.ring-inner small{font-size:.7em; color:var(--sage)}
.verdict .v-label{font-size:.78em; letter-spacing:.2em; color:var(--sage); font-weight:600}
.verdict .v-title{font-size:1.6em; font-weight:700; margin:4px 0}
.verdict .v-desc{font-size:.88em; color:var(--mint); opacity:.9}

.sec-label{font-size:.78em; font-weight:700; color:var(--muted); letter-spacing:.12em; margin:18px 0 10px}
.mrow{display:grid; grid-template-columns:72px minmax(0,1fr) 64px 70px; align-items:center; gap:10px;
      padding:11px 0; border-bottom:1px solid var(--line)}
.mrow:last-child{border-bottom:none}
.mname{font-weight:700; color:var(--dark); font-size:.92em}
.bar{height:9px; background:var(--mint); border-radius:6px; position:relative; overflow:visible}
.bar-fill{height:100%%; border-radius:6px; background:linear-gradient(90deg,var(--pistachio),var(--emerald))}
.bar-fill.hi{background:linear-gradient(90deg,var(--moss),var(--risk))}
.bar-th{position:absolute; top:-4px; width:2px; height:17px; background:var(--dark); border-radius:1px}
.mval{font-weight:600; text-align:right; font-size:.9em; color:var(--ink)}
.badge-s{font-size:.72em; font-weight:700; padding:5px 0; border-radius:20px; text-align:center; white-space:nowrap}
.badge-s.ok{background:var(--mint); color:var(--emerald)}
.badge-s.hi{background:var(--risk-bg); color:var(--risk)}
.badge-s.na{background:#EEF1EC; color:var(--muted)}
.note{font-size:.78em; color:var(--muted); margin-top:14px; line-height:1.6}
.footer{text-align:center; color:var(--olive); font-size:.8em; padding:10px 0 30px}
",
pal["mint"], pal["sage"], pal["pistachio"], pal["olive"], pal["moss"],
pal["forest"], pal["pine"], pal["emerald"], pal["bottle"], pal["dark"])

# -------------------------------------------------------------------
# 7. UI
# -------------------------------------------------------------------
ui <- fluidPage(
  title = "기업 부도 위험 예측",
  tags$head(tags$style(HTML(app_css))),

  # Hero
  div(class = "hero",
      div(class = "eyebrow", "Corporate Default Prediction", span(class = "demo-tag", "DEMO")),
      h1("기업 부도 위험 예측 시스템"),
      p("42개 재무지표와 기업 정보를 입력하면 통계 모델 3종과 머신러닝 모델 5종으로 부도 위험을 진단합니다."),
      p(class = "demo-note", "※ 원본 데이터는 비공개입니다. 이 데모의 모델은 합성(가상) 데이터로 학습되어 실제 예측 결과와 무관합니다."),
      div(class = "swatches",
          lapply(rev(pal), function(col) span(style = sprintf("background:%s", col))))
  ),

  div(class = "main",
      fluidRow(
        # ---------------- 입력 ----------------
        column(7,
               div(class = "card",
                   div(class = "card-title", span(class = "dot"), "재무 지표 입력"),
                   tabsetPanel(id = "input_groups", type = "pills",
                     tabPanel("생산·성장·수익성",
                              field_group("생산성 및 성장성", paste0("x", 1:3)),
                              field_group("수익성", paste0("x", 4:12))),
                     tabPanel("안정성",
                              field_group("안정성", paste0("x", 13:25))),
                     tabPanel("부채상환·유동성",
                              field_group("부채상환능력", paste0("x", 26:29)),
                              field_group("유동성", paste0("x", 30:32))),
                     tabPanel("활동성·기업정보",
                              field_group("활동성", paste0("x", 33:40)),
                              field_group("기업 정보", paste0("x", 41:42),
                                          extra = tagList(
                                            div(class = "field", selectInput("x43",
                                                tagList(span(class = "vcode", "X43"), span(class = "vname", "업종")),
                                                choices = lvl("x43"))),
                                            div(class = "field", selectInput("x44",
                                                tagList(span(class = "vcode", "X44"), span(class = "vname", "규모")),
                                                choices = lvl("x44"))))))
                   ),
                   div(class = "btn-row",
                       actionButton("predict_button", "부도 위험 예측하기", class = "btn-go"),
                       actionButton("reset_button", "기본값 복원", class = "btn-reset"))
               )
        ),
        # ---------------- 결과 ----------------
        column(5,
               div(class = "card sticky",
                   div(class = "card-title", span(class = "dot"), "예측 결과"),
                   uiOutput("result_panel"))
        )
      ),
      div(class = "footer", "이론통계학2 팀 프로젝트 · 기업부도예측 | Demo build with synthetic data")
  )
)

# -------------------------------------------------------------------
# 8. Server
# -------------------------------------------------------------------
server <- function(input, output, session) {

  results <- reactiveVal(NULL)

  # 기본값 복원
  observeEvent(input$reset_button, {
    for (i in 1:42) updateNumericInput(session, paste0("x", i), value = get_def(paste0("x", i)))
    updateSelectInput(session, "x43", selected = lvl("x43")[1])
    updateSelectInput(session, "x44", selected = lvl("x44")[1])
    results(NULL)
  })

  observeEvent(input$predict_button, {
    withProgress(message = "분석 중...", value = 0, {

      # 1) 입력 수집
      incProgress(0.2)
      numeric_inputs <- lapply(1:42, function(i) as.numeric(input[[paste0("x", i)]]))
      names(numeric_inputs) <- paste0("x", 1:42)
      raw_lower <- as_tibble(c(numeric_inputs, list(x43 = input$x43, x44 = input$x44)))

      # 2) 통계 모델
      incProgress(0.3, detail = "통계 모델")
      stat_data <- tryCatch(preprocess_stat_models(raw_lower, median_values, factor_levels),
                            error = function(e) NULL)
      safe_pred <- function(m, type) {
        if (is.null(m) || is.null(stat_data)) return(NA_real_)
        tryCatch(as.numeric(predict(m, stat_data, type = type)[1]), error = function(e) NA_real_)
      }
      glm_score <- safe_pred(glm_model, "response")
      gam_score <- safe_pred(gam_model, "response")
      cox_score <- safe_pred(cox_model, "risk")

      # 3) ML 모델
      incProgress(0.3, detail = "머신러닝 모델")
      raw_upper <- raw_lower
      colnames(raw_upper) <- c(paste0("X", 1:42), "X43", "X44")
      raw_upper$y <- NA; raw_upper$delta <- NA; raw_upper$ID <- NA
      if (!is.null(factor_levels)) {
        if (length(factor_levels$x43) > 0) raw_upper$X43 <- factor(raw_upper$X43, levels = factor_levels$x43)
        if (length(factor_levels$x44) > 0) raw_upper$X44 <- factor(raw_upper$X44, levels = factor_levels$x44)
      }
      ml_data <- tryCatch(preprocess_ml_models(raw_upper, drop_cols_ml), error = function(e) NULL)

      calc_risk <- function(name) {
        model <- ml_models[[name]]; th <- as.numeric(ml_thresholds[[name]])
        if (is.null(model) || is.null(ml_data)) return(list(score = NA_real_, risk = "-", th = th))
        tryCatch({
          prob <- predict(model, new_data = ml_data, type = "prob") %>% pull(.pred_1)
          risk <- if (prob < 0.001) "Normal" else if (prob >= th) "High Risk" else "Normal"
          list(score = prob, risk = risk, th = th)
        }, error = function(e) list(score = NA_real_, risk = "Error", th = th))
      }
      ml_names <- c(lda = "LDA", knn = "KNN", svm = "SVM", rf = "RF", xgb = "XGBoost")
      ml_res <- lapply(names(ml_names), calc_risk); names(ml_res) <- names(ml_names)

      incProgress(0.2)
      results(list(
        stat = data.frame(Model = c("GLM", "GAM", "COX"),
                          Score = c(glm_score, gam_score, cox_score),
                          Type  = c("prob", "prob", "risk")),
        ml   = data.frame(Model = unname(ml_names),
                          Score = sapply(ml_res, `[[`, "score"),
                          Risk  = sapply(ml_res, `[[`, "risk"),
                          Th    = sapply(ml_res, `[[`, "th"))
      ))
    })
  })

  # ---------- 결과 렌더링 ----------
  fmt <- function(x, d = 4) ifelse(is.na(x), "–", formatC(x, format = "f", digits = d))

  model_row <- function(name, score, status = NULL, th = NA, is_prob = TRUE) {
    w  <- if (is_prob && !is.na(score)) max(min(score, 1), 0) * 100 else 0
    hi <- identical(status, "High Risk")
    badge <- if (is.null(status)) div(class = "badge-s na", if (is_prob) "확률" else "상대위험")
             else if (hi) div(class = "badge-s hi", "고위험")
             else if (status == "Normal") div(class = "badge-s ok", "정상")
             else div(class = "badge-s na", status)
    div(class = "mrow",
        div(class = "mname", name),
        if (is_prob) div(class = "bar",
                         div(class = paste("bar-fill", if (hi) "hi"), style = sprintf("width:%.1f%%", w)),
                         if (!is.na(th)) div(class = "bar-th", title = paste("임계값", fmt(th)),
                                             style = sprintf("left:calc(%.1f%% - 1px)", min(th, 1) * 100)))
        else div(class = "mval", style = "text-align:left; color:var(--muted); font-weight:500; font-size:.78em; white-space:nowrap", "hazard ratio"),
        div(class = "mval", fmt(score)),
        badge)
  }

  output$result_panel <- renderUI({
    r <- results()
    if (is.null(r)) {
      return(div(class = "empty",
                 div(class = "leaf", HTML("&#10047;")),
                 div("재무 지표를 입력한 뒤"), div(tags$b("부도 위험 예측하기"), "를 눌러주세요.")))
    }

    n_hi  <- sum(r$ml$Risk == "High Risk", na.rm = TRUE)
    n_tot <- nrow(r$ml)
    lv <- if (n_hi >= 4) "risk" else if (n_hi >= 2) "warn" else "safe"
    title <- c(safe = "안정", warn = "주의 필요", risk = "고위험")[[lv]]
    desc  <- c(safe = "대부분의 모델이 정상으로 판단했습니다.",
               warn = "일부 모델이 부도 위험 신호를 감지했습니다.",
               risk = "다수 모델이 높은 부도 위험을 경고합니다.")[[lv]]
    ring_col <- c(safe = pal[["pistachio"]], warn = pal[["mint"]], risk = "#D9826C")[[lv]]
    pct <- n_hi / n_tot * 100

    tagList(
      div(class = paste("verdict", lv),
          div(class = "ring",
              style = sprintf("background:conic-gradient(%s 0 %.1f%%, rgba(255,255,255,.15) %.1f%% 100%%)",
                              ring_col, pct, pct),
              div(class = "ring-inner", div(tags$b(n_hi), br(), tags$small(paste0("/ ", n_tot, " 모델"))))),
          div(div(class = "v-label", "OVERALL VERDICT"),
              div(class = "v-title", title),
              div(class = "v-desc", desc))),

      div(class = "sec-label", "MACHINE LEARNING · 임계값 기준 판정"),
      lapply(seq_len(nrow(r$ml)), function(i)
        model_row(r$ml$Model[i], r$ml$Score[i], r$ml$Risk[i], r$ml$Th[i])),

      div(class = "sec-label", "STATISTICAL MODELS · 부도 확률 / 위험도"),
      lapply(seq_len(nrow(r$stat)), function(i)
        model_row(r$stat$Model[i], r$stat$Score[i], NULL, NA, r$stat$Type[i] == "prob")),

      div(class = "note",
          "· 막대의 세로선은 모델별 분류 임계값(90% 분위)입니다.", br(),
          "· COX는 확률이 아닌 상대위험도(hazard ratio) 값입니다.", br(),
          "· 종합 판정: 고위험 판정 모델 수 0–1 안정 · 2–3 주의 · 4–5 고위험")
    )
  })
}

shinyApp(ui, server)
