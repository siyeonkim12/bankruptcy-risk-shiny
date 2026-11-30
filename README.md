# 기업 부도 위험 예측 시스템 · Corporate Default Risk Prediction

42개 재무지표와 업종·규모 정보로 기업의 부도 위험을 예측하는 **R Shiny 대시보드**입니다.
통계 모델 3종(GLM · GAM · Cox)과 머신러닝 모델 5종(LDA · KNN · SVM · Random Forest · XGBoost)의 예측을 한 화면에서 비교하고, 모델별 임계값을 기준으로 종합 위험도를 판정합니다.

> 🔗 **Live App:** https://siyeonkim.shinyapps.io/bankruptcy-risk/
> (배포된 앱은 실제 프로젝트에서 학습한 모델을 사용합니다. 이 저장소의 `model/`은 합성 데이터 데모 모델입니다.)
> 📚 이론통계학2 5인 팀 프로젝트 (2025-2학기)

![app screenshot](docs/screenshot.jpg)

---

## ⚠️ 데이터 관련 안내

프로젝트에 사용한 원본 기업 데이터는 이 저장소에 포함하지 않았습니다.
그래서 `model/` 폴더에는 변수 구조만 같은 **합성(가상) 데이터로 학습한 데모 모델**만 들어 있습니다.
데모 앱의 예측값은 실제 프로젝트 결과와 관계가 없습니다.

- 합성 데이터 생성과 모델 학습: [`scripts/make_demo_models.R`](scripts/make_demo_models.R)
- 합성 데이터는 실제 데이터의 분포나 통계량을 참고하지 않고 임의로 정한 값으로 만들었습니다.

---

## 주요 기능

- **재무지표 입력**: 생산·성장·수익성 / 안정성 / 부채상환·유동성 / 활동성·기업정보의 4개 탭, 총 44개 변수
- **8개 모델 동시 예측**
  - ML 모델은 학습 데이터 예측확률의 90% 분위수를 임계값으로 써서 정상/고위험을 판정
  - GLM·GAM은 부도 확률, Cox는 상대위험도(hazard ratio)를 표시
- **종합 판정**: 5개 ML 모델 중 고위험으로 판정한 모델 수에 따라 안정(0–1) · 주의(2–3) · 고위험(4–5)
- **시각화**: 모델별 확률 막대 위에 임계값 표시, 판정 결과를 원형 게이지로 표시

## 모델링 파이프라인

| 구분 | 모델 | 전처리 |
|---|---|---|
| 통계 모델 | GLM (logit), GAM (`mgcv`), Cox PH (`survival`) | 결측코드(±9999.99) → NA, 다중공선성 변수 10개 제거, 분포에 따라 log / sqrt / 세제곱근 변환, 중앙값 대체 |
| 머신러닝 | LDA, KNN, SVM (RBF), Random Forest, XGBoost (`tidymodels`) | 결측코드 → NA, recipe 안에서 중앙값 대체 · 더미화 · 정규화 |

## 분석 코드 (`analysis/`)

| 파트 | 내용 | 파일 |
|---|---|---|
| Part 1–3 | **통계 모형** — 결측코드 처리, IQR 기반 이상치 기업 제거, 분포별 변수 변환, 중앙값 대치, 고상관 변수 제거 → Probit · Logit · Gompit GLM AIC 비교, GAM(step.Gam), Cox 비례위험모형(stepAIC) → 10분위 등급별 실제 부도율과 Lift chart, Test 기업 상위 10% 부도 지표 산출 | [`Part1-3_GLM_GAM_Cox.Rmd`](analysis/Part1-3_GLM_GAM_Cox.Rmd) |
| Part 4 | **머신러닝 모형** — tidymodels로 LDA · KNN · SVM · RF · XGBoost 적합, 층화 CV와 하이퍼파라미터 튜닝, SMOTE 비교, Lift chart, 통계 모형과의 교차검증 비교 | [`Part4_ML.Rmd`](analysis/Part4_ML.Rmd) |

실행하려면 `analysis/data/bankruptcy.xls`에 데이터를 두고 Part 1–3 → Part 4 순서로 실행합니다.
Part 1–3의 마지막 청크가 `glm.rds`, `gam.rds`, `cox.rds`, `train.xlsx`를 저장하고, Part 4가 이를 읽습니다.
(실행 시간 참고: Part 1–3 약 25분, Part 4 약 10분)

## 프로젝트 구조

```
├── analysis/                  # 분석 코드 (Part 1–3 통계 모형, Part 4 머신러닝)
├── app.R                      # Shiny 앱 (UI + Server)
├── R/preprocess.R             # 공통 전처리 함수
├── scripts/make_demo_models.R # 합성 데이터 생성 + 데모 모델 학습
├── model/                     # 데모 모델 (.rds, 합성 데이터 기반)
└── docs/                      # 앱 화면 이미지
```

## 실행 방법

```r
# 1) 패키지 설치
install.packages(c("shiny", "dplyr", "tidyr", "tibble", "tidymodels", "themis", "discrim",
                   "MASS", "ranger", "xgboost", "kernlab", "kknn", "mgcv", "survival"))

# 2) (선택) 데모 모델 다시 생성 — model/ 폴더에 이미 포함되어 있음
#    터미널: Rscript scripts/make_demo_models.R

# 3) 앱 실행
shiny::runApp()
```

## 배포 (shinyapps.io)

```r
rsconnect::deployApp(appFiles = c("app.R", "R/preprocess.R", list.files("model", full.names = TRUE)))
```




## Tech Stack

`R` · `Shiny` · `tidymodels` · `mgcv` · `survival` · `ranger` · `xgboost` · `kernlab` · `knn`

## Shiny App

🔗 **https://siyeonkim.shinyapps.io/bankruptcy-risk/**

![Bankruptcy risk live app](docs/app-live.jpg)
