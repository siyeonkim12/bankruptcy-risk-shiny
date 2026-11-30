# ===================================================================
# 데모용 합성 데이터 생성 + 모델 학습
# -------------------------------------------------------------------
# 실제 프로젝트 데이터는 비공개이므로, 변수 구조(X1~X44)만 동일한
# 가상의 기업 데이터를 만들어 앱과 같은 인터페이스의 모델을 학습합니다.
# 생성된 값은 실제 데이터의 분포/통계와 무관한 임의의 값입니다.
#
# 실행 (프로젝트 루트에서):  Rscript scripts/make_demo_models.R
# 결과:  model/ 폴더에 앱이 읽는 .rds 파일 8개 생성
# ===================================================================

suppressMessages({
  library(dplyr); library(tidyr); library(tibble)
  library(tidymodels); library(discrim)
  library(MASS); library(ranger); library(xgboost); library(kernlab); library(kknn)
  library(mgcv); library(survival)
})
tidymodels_prefer(quiet = TRUE)
set.seed(2025)

source("R/preprocess.R")
dir.create("model", showWarnings = FALSE)

# -------------------------------------------------------------------
# 1. 합성 데이터
# -------------------------------------------------------------------
n <- 3000

industry_lv <- c("건설업", "경공업", "도소매", "서비스", "중공업")
size_lv     <- c("개인", "비외감1", "비외감2", "소호", "외감")

x43 <- sample(industry_lv, n, replace = TRUE, prob = c(.15, .25, .25, .2, .15))
x44 <- sample(size_lv,     n, replace = TRUE, prob = c(.15, .2, .2, .15, .3))
size_eff <- c("개인" = -.4, "비외감1" = -.1, "비외감2" = 0, "소호" = -.3, "외감" = .4)[x44]
ind_eff  <- c("건설업" = -.3, "경공업" = 0, "도소매" = .1, "서비스" = .1, "중공업" = -.1)[x43]

# 잠재 '재무 건전성' 점수 (높을수록 건전)
z <- rnorm(n) + 0.5 * size_eff + 0.5 * ind_eff

# 변수별 임의의 대표값(중앙값)과 방향: +1 = 높을수록 건전, -1 = 높을수록 위험
spec <- tribble(
  ~var,  ~med, ~dir,
  "x1",   15,  1,  "x2",  10,  1,  "x3",  10, -1,  "x4",  5,   1,
  "x5",    4, -1,  "x6",   3, -1,  "x7",  8,   1,  "x8",  20,  1,
  "x9",    4,  1,  "x10",  3,  1,  "x11", 5,   1,  "x12", 5,   1,
  "x13",  60, -1,  "x14", 40, -1,  "x15", 120, -1, "x16", 180, -1,
  "x17",  60, -1,  "x18", 30, -1,  "x19", 110, -1, "x20", 120,  1,
  "x21",  20,  1,  "x22", 35,  1,  "x23", 35,  -1, "x24", 150,  1,
  "x25", 120, -1,  "x26",  3,  1,  "x27", 50,  -1, "x28", 15,   1,
  "x29",  10,  1,  "x30", 15,  1,  "x31", 65,  -1, "x32", 10,   1,
  "x33",   1.5, 1, "x34",  4,  1,  "x35",  8,   1, "x36",  6,   1,
  "x37",   3,  1,  "x38", 10,  1,  "x39", 12,   1, "x40",  1.2, 1
)

X <- sapply(seq_len(nrow(spec)), function(i) {
  round(exp(log(spec$med[i]) + 0.35 * spec$dir[i] * z + rnorm(n, 0, 0.55)), 2)
})
colnames(X) <- spec$var
X <- as_tibble(X)
X$x41 <- round(rnorm(n, 9.5 + 1.2 * size_eff + 0.3 * z, 1.1), 2)  # 로그매출액
X$x42 <- round(X$x41 + rnorm(n, 0.6, 0.4), 2)                      # 로그자산

# 일부 결측 코드(9999.99) 삽입 — 앱 전처리 로직 확인용
miss_idx <- cbind(sample(n, 150, TRUE), sample(1:40, 150, TRUE))
for (k in seq_len(nrow(miss_idx))) X[[miss_idx[k, 2]]][miss_idx[k, 1]] <- 9999.99

# 부도 여부(y)와 생존시간(time)
p_def <- plogis(-3.0 - 1.7 * z)
y     <- rbinom(n, 1, p_def)
time  <- pmax(1, round(rexp(n, rate = 0.08 * exp(-1.2 * z))))
time[y == 0] <- pmax(time[y == 0], 36)   # 비부도 기업은 관찰 종료 시점까지 생존

raw <- bind_cols(X, tibble(x43 = x43, x44 = x44, y = y, time = time, ID = seq_len(n)))
cat(sprintf("합성 데이터: %d개 기업, 부도율 %.1f%%\n", n, mean(y) * 100))

# -------------------------------------------------------------------
# 2. 통계 모델 (GLM / GAM / COX)
# -------------------------------------------------------------------
factor_levels <- list(x43 = industry_lv, x44 = size_lv)

# 변환 후 중앙값 (결측 대체용) — 합성 데이터 기준
tmp <- preprocess_stat_models(raw, list(), factor_levels)
num_cols <- grep("^x[0-9]+$", names(tmp), value = TRUE)
num_cols <- num_cols[sapply(tmp[num_cols], is.numeric)]
median_values <- lapply(tmp[num_cols], function(v) median(v[is.finite(v)], na.rm = TRUE))

stat_df <- preprocess_stat_models(raw, median_values, factor_levels) %>% dplyr::select(-ID)
pred_vars <- setdiff(names(stat_df), c("y", "time"))

glm_model <- glm(reformulate(pred_vars, "y"), data = stat_df, family = binomial)

smooth_vars <- intersect(c("x16", "x20", "x22", "x9"), pred_vars)
gam_terms <- c(sprintf("s(%s, k = 5)", smooth_vars), setdiff(pred_vars, smooth_vars))
gam_model <- gam(reformulate(gam_terms, "y"), data = stat_df, family = binomial)

cox_model <- coxph(reformulate(pred_vars, "Surv(time, y)"), data = stat_df)

# 모델 객체에서 학습 데이터 제거 (용량 절감)
glm_model$data <- NULL; glm_model$model <- NULL
cox_model$y <- NULL

# -------------------------------------------------------------------
# 3. ML 모델 (LDA / KNN / SVM / RF / XGBoost)
# -------------------------------------------------------------------
drop_cols <- "X34"

ml_df <- raw
colnames(ml_df)[1:44] <- toupper(colnames(ml_df)[1:44])
ml_df <- ml_df %>%
  mutate(X43 = factor(X43, levels = industry_lv),
         X44 = factor(X44, levels = size_lv),
         y   = factor(y, levels = c(0, 1)),
         delta = as.numeric(as.character(y))) %>%
  dplyr::select(-time)
ml_df <- preprocess_ml_models(ml_df, drop_cols)

rec <- recipe(y ~ ., data = ml_df %>% dplyr::select(-ID, -delta)) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_YeoJohnson(all_numeric_predictors()) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_zv(all_predictors()) %>%
  step_normalize(all_numeric_predictors())

specs <- list(
  lda = discrim_linear() %>% set_engine("MASS"),
  knn = nearest_neighbor(neighbors = 25) %>% set_engine("kknn") %>% set_mode("classification"),
  svm = svm_rbf() %>% set_engine("kernlab") %>% set_mode("classification"),
  rf  = rand_forest(trees = 300, min_n = 10) %>% set_engine("ranger") %>% set_mode("classification"),
  xgb = boost_tree(trees = 200, tree_depth = 4, learn_rate = 0.05) %>%
          set_engine("xgboost") %>% set_mode("classification")
)

ml_models <- lapply(names(specs), function(m) {
  cat("학습 중:", m, "\n")
  workflow() %>% add_recipe(rec) %>% add_model(specs[[m]]) %>% fit(ml_df)
})
names(ml_models) <- names(specs)

# 임계값: 학습 데이터 예측확률의 90% 분위수
ml_thresholds <- lapply(ml_models, function(wf) {
  quantile(predict(wf, ml_df, type = "prob")$.pred_1, 0.9)
})

# -------------------------------------------------------------------
# 4. 저장
# -------------------------------------------------------------------
default_values <- lapply(raw[paste0("x", 1:42)], function(v) median(v[v != 9999.99]))

saveRDS(glm_model,      "model/glm.rds")
saveRDS(gam_model,      "model/gam.rds")
saveRDS(cox_model,      "model/cox.rds")
saveRDS(median_values,  "model/my_median_values.rds")
saveRDS(factor_levels,  "model/my_factor_levels.rds")
saveRDS(drop_cols,      "model/drop_cols.rds")
saveRDS(list(models = ml_models, thresholds = ml_thresholds), "model/final_models.rds")
saveRDS(default_values, "model/default_values.rds")

cat("\n완료! model/ 폴더 파일:\n")
print(file.info(list.files("model", full.names = TRUE))[, "size", drop = FALSE])
