# ===================================================================
# 전처리 함수 (앱과 모델 학습 스크립트에서 공통 사용)
# ===================================================================

# [Type 1] GLM / GAM / COX
#  - 결측 코드(±9999.99) → NA
#  - 다중공선성/비유의 변수 제거
#  - 분포 형태에 따라 log / sqrt / 세제곱근 변환
#  - 범주형 factor 처리, 중앙값 대체
preprocess_stat_models <- function(data, median_values_list, factor_levels_list) {
  cols_to_check <- colnames(data)[grep("^x[0-9]+", colnames(data))]
  cols_to_check <- cols_to_check[1:min(length(cols_to_check), 42)]
  if (length(cols_to_check) > 0) {
    data <- data %>% mutate(across(all_of(cols_to_check), ~ replace(., . == 9999.99 | . == -9999.99, NA_real_)))
  }
  drop_var_names <- c('x4','x13','x15','x24','x28','x31','x32','x34','x35','x38')
  data <- data[, setdiff(colnames(data), drop_var_names), drop = FALSE]
  log_vars  <- paste0("x", c(1:3,7,8,12,14,16,17,20,22,23,25:27,33,37,40))
  sqrt_vars <- paste0("x", c(5,11,18))
  cbrt_vars <- paste0("x", c(6,9,10,19,21,29,30,36,39))
  curr_cols <- colnames(data)
  data <- data %>%
    mutate(across(any_of(intersect(log_vars,  curr_cols)), ~ log(. + 1))) %>%
    mutate(across(any_of(intersect(sqrt_vars, curr_cols)), ~ sqrt(.))) %>%
    mutate(across(any_of(intersect(cbrt_vars, curr_cols)), ~ (. ^ (1/3))))
  factor_vars <- intersect(names(factor_levels_list), colnames(data))
  if (length(factor_vars) > 0) {
    data <- data %>% mutate(across(all_of(factor_vars), ~ factor(., levels = factor_levels_list[[cur_column()]])))
  }
  impute_cols <- intersect(names(median_values_list), colnames(data))
  if (length(impute_cols) > 0) {
    data <- data %>% replace_na(median_values_list[impute_cols])
  }
  data
}

# [Type 2] ML 모델 (tidymodels workflow 내부 recipe가 나머지 처리)
preprocess_ml_models <- function(data, drop_list) {
  data %>%
    mutate(across(where(is.numeric), ~ replace(., . == 9999.99 | . == -9999.99, NA_real_))) %>%
    dplyr::select(-dplyr::any_of(drop_list))
}
