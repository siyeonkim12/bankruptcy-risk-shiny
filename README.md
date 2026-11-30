# 기업 부도 위험 예측 시스템 · Corporate Default Risk Prediction

42개 재무지표와 업종·규모 정보로 기업의 부도 위험을 예측하는 **R Shiny 대시보드**입니다.
통계 모델 3종(GLM · GAM · Cox)과 머신러닝 모델 5종(LDA · KNN · SVM · Random Forest · XGBoost)의 예측을 한 화면에서 비교하고, 모델별 임계값을 기준으로 종합 위험도를 판정합니다.

> 🔗 **Live App:** https://siyeonkim.shinyapps.io/bankruptcy-risk/
> (배포된 앱은 실제 프로젝트에서 학습한 모델을 사용합니다. 이 저장소의 `model/`은 합성 데이터 데모 모델입니다.)
> 📚 이론통계학2 5인 팀 프로젝트 (2025-2학기)

![app screenshot](docs/screenshot.jpg)

---

## ⚠️ 데이터 관련 안내

프로젝트에 사용한 원본 기업 데이터는 **외부 공개가 금지된 비공개 데이터**라 이 저장소에 포함하지 않았습니다.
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

## 프로젝트 구조

```
├── app.R                      # Shiny 앱 (UI + Server)
├── R/preprocess.R             # 공통 전처리 함수
├── scripts/make_demo_models.R # 합성 데이터 생성 + 데모 모델 학습
├── model/                     # 데모 모델 (.rds, 합성 데이터 기반)
└── docs/screenshot.jpg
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

> ⚠️ 실제 데이터로 학습한 모델 파일을 `model/`에 넣은 상태로 커밋하거나 배포하지 마세요. 학습 데이터 일부가 모델 객체 안에 저장됩니다(예: KNN).

## 담당 역할

- _(예: Shiny 대시보드 UI/UX 설계 및 구현, 배포)_
- _(예: 전처리 파이프라인 / 특정 모델 담당)_

## Tech Stack

`R` · `Shiny` · `tidymodels` · `mgcv` · `survival` · `ranger` · `xgboost` · `kernlab` · `kknn`
Font: 나눔바른고딕 (NanumBarunGothic)
