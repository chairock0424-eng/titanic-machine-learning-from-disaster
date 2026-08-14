# Titanic - Machine Learning from Disaster: 분석 리포트

Kaggle [Titanic: Machine Learning from Disaster](https://www.kaggle.com/c/titanic) 대회를 데이터 전처리 → EDA → 파생 변수 설계 → 모델링 → 검증 방법론 개선 순서로 진행한 기록입니다. 전체 코드는 [`titanic_analysis.ipynb`](titanic_analysis.ipynb), 진행 체크리스트는 [`README.md`](README.md)에 있습니다.

## 목차

1. [데이터 개요](#1-데이터-개요)
2. [데이터 전처리](#2-데이터-전처리)
3. [이상치 확인](#3-이상치-확인)
4. [EDA: 컬럼별 생존 분포](#4-eda-컬럼별-생존-분포)
5. [파생 변수 및 상호작용 탐색](#5-파생-변수-및-상호작용-탐색)
6. [파생 변수 설계](#6-파생-변수-설계)
7. [모델링](#7-모델링)
8. [검증 방법론의 함정과 개선](#8-검증-방법론의-함정과-개선)
9. [최종 결과](#9-최종-결과)
10. [배운 점](#10-배운-점)

---

## 1. 데이터 개요

| 구분 | 행 수 | 컬럼 수 |
|---|---|---|
| train | 891 | 12 (`Survived` 포함) |
| test | 418 | 11 |

| 컬럼 | 설명 |
|---|---|
| Pclass | 객실 등급 (1/2/3) — 사회경제적 지위 대용 지표 |
| Name | 이름 (Mr/Mrs/Miss 등 호칭 포함) |
| Sex | 성별 |
| Age | 나이 (결측 존재) |
| SibSp / Parch | 동승 형제자매·배우자 수 / 동승 부모·자녀 수 |
| Ticket / Fare | 티켓 번호 / 요금 |
| Cabin | 객실 번호 (결측 매우 많음) |
| Embarked | 탑승 항구 (C/Q/S) |

결측치 현황 (중복 행은 없음):

| 컬럼 | train 결측 | test 결측 |
|---|---|---|
| Age | 177 | 86 |
| Cabin | 687 (77%) | 327 (78%) |
| Embarked | 2 | 0 |
| Fare | 0 | 1 |

## 2. 데이터 전처리

| 컬럼 | 처리 방법 |
|---|---|
| `Age` | `Pclass` x `Sex` 그룹별 median으로 채움 |
| `Embarked` | train 기준 최빈값(mode)으로 채움 |
| `Cabin` | 결측이 77%로 값 자체 활용이 어려워, "객실 정보 유무"를 나타내는 `HasCabin` 이진 피처로 대체. 결측 전에 첫 글자를 `Deck`으로 별도 보존(결측은 `"U"`) |
| `Fare` (test만 결측 1건) | `Pclass` 그룹별 median으로 채움 |

## 3. 이상치 확인

IQR(1.5×IQR) 기준으로 수치형 컬럼의 이상치 비율을 확인했습니다.

![이상치 boxplot](report/images/01_outlier_boxplot.png)

| 컬럼 | 정상범위 | 이상치 수 | 비율 |
|---|---|---|---|
| Age | [-0.25, 57.75] | 33 | 3.7% |
| Fare | [-26.72, 65.63] | 116 | 13.0% |
| SibSp | [-1.50, 2.50] | 46 | 5.2% |
| Parch | [0.00, 0.00] | 213 | 23.9% |

**제거하지 않기로 결정.** 근거:
- `Fare`의 고액 요금은 1등급 승객이며 생존률과 직결되는 실제 신호
- `Parch`의 23.9%는 착시에 가까움 — Q1=Q3=0이라 IQR 범위가 `[0, 0]`이 되어 1 이상인 값이 모두 이상치로 잡힌 것. 카운트형(zero-inflated) 변수에 IQR 기준 자체가 부적합
- 891행짜리 작은 데이터에서 13~24%를 제거하면 정보 손실이 큼

## 4. EDA: 컬럼별 생존 분포

범주형 피처는 카테고리별 생존율(bar, 점선은 전체 평균)로, 연속형 피처는 `Survived` 그룹별 분포로 비교했습니다.

![범주형 생존율](report/images/02_categorical_survival.png)

| 피처 | 핵심 패턴 |
|---|---|
| Pclass | 1등급 63.0% → 2등급 47.3% → 3등급 24.2% |
| Sex | 여성 74.2% vs 남성 18.9% — 가장 강력한 단일 변수 |
| Embarked | C 55.4% > Q 39.0% > S 33.9% |
| HasCabin | 있음 66.7% vs 없음 30.0% |
| SibSp / Parch | 1~2명 동반 시 생존율이 0명보다 오히려 높고, 4명 이상부터 급락 — 선형이 아닌 역U자형 |

![연속형 분포](report/images/03_numeric_survival.png)

| 피처 | 생존자 평균 | 사망자 평균 |
|---|---|---|
| Age | 28.1 | 29.7 (차이 크지 않음) |
| Fare | 48.4 | 22.1 (뚜렷한 차이) |

## 5. 파생 변수 및 상호작용 탐색

### Title (호칭)

`Name`에서 정규식으로 호칭을 추출하고, 희귀 호칭은 `Rare`로 통합했습니다.

![Title별 생존율](report/images/04_title_survival.png)

| Title | 생존율 | 인원 |
|---|---|---|
| Mrs | 79.4% | 126 |
| Miss | 70.3% | 185 |
| Master | 57.5% | 40 |
| Rare | 34.8% | 23 |
| Mr | 15.7% | 517 |

`Sex`보다 세분화된 신호를 담고 있음 (특히 `Master`는 남성인데도 생존율이 높음).

### FamilySize / IsAlone

![FamilySize·IsAlone](report/images/05_familysize_isalone.png)

`FamilySize = SibSp + Parch + 1`. 2~4명일 때 생존율이 최고(55~72%)이고, 혼자(30.4%)이거나 5명 이상(대체로 20% 이하)이면 낮아지는 역U자 패턴을 재확인했습니다.

### Pclass x Sex 상호작용

![Pclass x Sex](report/images/06_pclass_sex.png)

| | female | male |
|---|---|---|
| 1등급 | 96.8% | 36.9% |
| 2등급 | 92.1% | 15.7% |
| 3등급 | 50.0% | 13.5% |

3등급 여성(50.0%)은 1·2등급 여성(92~97%)과 큰 차이를 보여, "여성/아동 우선"도 객실 등급의 영향을 크게 받았음을 보여줍니다.

### 상관관계

![상관관계 히트맵](report/images/07_correlation_heatmap.png)

## 6. 파생 변수 설계

EDA 결과를 반영해 다음 파생 변수를 추가했습니다.

| 변수 | 정의 | 근거 |
|---|---|---|
| `IsChild` | Age < 12 | `Title=Master`가 못 잡는 어린 여자아이까지 포함 |
| `FamilySizeGroup` | FamilySize를 Alone(1)/Small(2~4)/Large(5+)로 구간화 | 역U자 패턴을 범주형으로 명시 |
| `FarePerPerson` | Fare / FamilySize | 그룹 티켓 합산 요금을 1인당으로 보정 |
| `Pclass_Sex` | Pclass와 Sex 결합 문자열 | 교차 상호작용을 명시적 피처로 반영 |
| `TicketGroupSize` | 동일 `Ticket`을 공유하는 인원 수 (train+test 합산) | 혈연 아닌 동행자까지 포착 |
| `Deck` | `Cabin` 첫 글자 (결측 "U") | HasCabin보다 세분화된 객실 위치 정보 |

![파생 변수 생존율](report/images/08_derived_features_survival.png)

- `IsChild`: 아동 57.4% vs 성인 36.8%
- `FamilySizeGroup`: Small 57.9% > Alone 30.4% > Large 16.1%
- `Pclass_Sex`: 1등급 여성 96.8% ~ 3등급 남성 13.5%까지 6개 조합이 뚜렷하게 분리

![TicketGroupSize·Deck 생존율](report/images/09_ticket_deck_survival.png)

- `TicketGroupSize`: 2~4명 51~73%로 최고, 혼자(27.0%)와 5명 이상은 낮음 — FamilySize와 유사하지만 독립적인 신호
- `Deck`: D/E/B 데크 74~76%로 최고, 결측(`U`, 다수 687명) 30.0%로 최저

## 7. 모델링

### 7.1 인코딩 & baseline 비교

범주형(Embarked/Title/FamilySizeGroup/Pclass_Sex 등)을 원-핫 인코딩하고, train/test를 합쳐서 인코딩해 컬럼 구성을 일치시켰습니다. `LogisticRegression`(베이스라인) / `RandomForest` / `GradientBoosting`을 5-fold Stratified CV로 비교했습니다.

![baseline CV 비교](report/images/10_baseline_cv_comparison.png)

| 모델 | CV 정확도 |
|---|---|
| LogisticRegression | 0.8305 ± 0.0099 |
| RandomForest | 0.8249 ± 0.0133 |
| GradientBoosting | 0.8339 ± 0.0179 |

### 7.2 Feature Importance로 피처 정리

RandomForest의 feature importance를 확인해 원본 피처와 정보가 겹치는 파생 변수를 정리했습니다.

![Feature Importance](report/images/11_feature_importance.png)

- 상위: `Age`(0.195), `FarePerPerson`(0.133), `Fare`(0.129), `Title_Mr`(0.103), `Sex`(0.093)
- 하위(제거 대상): `IsAlone`(0.005), `Title_Rare`(0.005), `Pclass_Sex_*`(0.01~0.03으로 여러 더미에 분산), `IsChild`(0.012), `FamilySizeGroup_*`(0.01~0.015)

`IsAlone`, `FamilySizeGroup`, `Pclass_Sex`, `IsChild`를 제거(각각 `FamilySize`, `Pclass`+`Sex`, `Title`로 대체 가능한 중복 정보)하고 재비교했습니다.

![피처 정리 후 CV 비교](report/images/12_pruned_cv_comparison.png)

| 모델 | 정리 전 | 정리 후 |
|---|---|---|
| LogisticRegression | 0.8305 | **0.8328** |
| RandomForest | 0.8249 | 0.8193 |
| GradientBoosting | 0.8339 | **0.8372** |

## 8. 검증 방법론의 함정과 개선

이 프로젝트에서 가장 중요한 교훈은 **모델 성능이 아니라 검증 방법**에서 나왔습니다. 튜닝을 4차례 반복하며 실제 Kaggle 리더보드(LB) 점수와 대조한 과정입니다.

### 시도 1: 단순 GridSearchCV (홀드아웃 없음)

`GradientBoosting`을 5-fold CV `GridSearchCV`로 튜닝 → Best CV accuracy **0.843** (`max_depth=4`, `n_estimators=200`, `learning_rate=0.01`)

→ 제출 결과 **LB 0.7488**. CV와 LB 사이 9.4%p라는 큰 갭 발생.

**원인 진단**: `GridSearchCV`는 여러 파라미터 조합 중 CV 폴드에 가장 잘 맞는 조합을 고르는 과정 자체에 낙관적 편향이 있고, 작은 데이터(891행)에서 `max_depth=4`/`n_estimators=200`은 과적합하기 쉬운 조합이었습니다.

### 시도 2: 홀드아웃 검증 + 보수적 그리드

튜닝에 전혀 쓰지 않은 20% 홀드아웃을 떼어두고, `GradientBoosting` 그리드를 더 얕고 보수적으로(`max_depth` 1~3, `subsample`/`min_samples_leaf` 추가) 좁혀 재튜닝.

→ Train-CV 0.837 / 홀드아웃 0.793 → 제출 결과 **LB 0.78229** (지금까지 최고 기록)

### 시도 3: 3개 모델 모두 홀드아웃 검증

`LogisticRegression`/`RandomForest`/`GradientBoosting`을 동일한 홀드아웃(178개)으로 비교.

| 모델 | Train-CV | 홀드아웃 |
|---|---|---|
| **LogisticRegression** | 0.8287 | **0.8212** |
| RandomForest | 0.8372 | 0.8101 |
| GradientBoosting | 0.8371 | 0.7933 |

홀드아웃 기준 최고인 LogisticRegression(`C=0.1`)을 최종 모델로 선택 → 제출 결과 **LB 0.77272**. 홀드아웃에서 가장 높았던 모델이 오히려 LB에서 GradientBoosting(0.78229)보다 낮게 나옴.

**원인 진단**: 178개짜리 단일 홀드아웃의 정확도 추정치는 표준편차가 ±3%p 안팎이라, "LogisticRegression이 더 낫다"는 결론 자체가 이 특정 random split(`random_state=42`)에서의 노이즈였을 가능성이 큼.

### 시도 4: TicketGroupSize/Deck 추가 + Repeated CV + 앙상블

새 피처(`TicketGroupSize`, `Deck`)를 추가하고, 단일 홀드아웃 대신 **Repeated Stratified 5-Fold x 5회(25번 평가)**로 튜닝·비교를 안정화했습니다. 튜닝된 3개 모델을 `VotingClassifier`(soft voting)로 앙상블한 것도 후보에 포함했습니다.

![Repeated CV 비교](report/images/13_repeated_cv_comparison.png)

| 모델 | Repeated CV 평균 | 표준편차 |
|---|---|---|
| LogisticRegression | 0.8251 | ±0.0267 |
| RandomForest | 0.8294 | ±0.0195 |
| GradientBoosting | 0.8316 | ±0.0212 |
| **VotingEnsemble** | **0.8328** | ±0.0213 |

VotingEnsemble이 최고 평균으로 최종 모델로 선택 → 제출 결과 **LB 0.77511**.

표준편차가 전부 ±0.02~0.03대인데, 이게 정직한 그림입니다. 시도 3에서 봤던 "LogisticRegression이 확실히 낫다"는 차이는 사실 이 노이즈 범위 안에 있었던 것입니다.

## 9. 최종 결과

| 시도 | 방법 | LB 점수 |
|---|---|---|
| 1 | GradientBoosting, 홀드아웃 없이 튜닝 | 0.7488 |
| 2 | GradientBoosting, 홀드아웃 + 보수적 그리드 | **0.78229** (최고) |
| 3 | LogisticRegression, 3모델 홀드아웃 비교 후 선택 | 0.77272 |
| 4 | VotingEnsemble, 신규 피처 + Repeated CV | 0.77511 |

`test.csv`가 418행이라 정확도 추정치의 표준편차가 대략 ±2%p(95% 신뢰구간 ±4%p 안팎)입니다. 시도 2·3·4는 서로 1%p 이내에 몰려 있어 **방법론의 우열이 아니라 노이즈 범위 안의 차이**로 판단했고, 이 지점에서 튜닝을 마무리했습니다. 시도 1만 과적합으로 확실히 더 나쁜 결과였습니다.

최종적으로 노트북에 남긴 모델은 **VotingEnsemble**(LogisticRegression + RandomForest + GradientBoosting, soft voting)입니다. 단일 LB 숫자로는 시도 2가 근소 우위였지만, 검증 방법(Repeated CV)이 가장 신뢰할 수 있는 시도 4의 결과물을 최종안으로 채택했습니다.

## 10. 배운 점

- `GridSearchCV`의 `best_score_`는 여러 파라미터 조합 중 최고값을 고르는 과정에서 낙관적으로 부풀려질 수 있다. 작은 데이터셋에서는 CV와 실제 LB 사이 갭이 커질 수 있다.
- 트리 모델은 `max_depth`와 `n_estimators`를 줄이는 것만으로도 과적합을 크게 줄일 수 있다.
- **단일 80/20 홀드아웃으로 모델을 비교하는 건 위험하다.** 표본이 작을수록 한 번의 분할 결과에 과도한 의미를 부여하면 안 된다. Repeated CV처럼 여러 번 평가해 평균과 표준편차를 함께 보는 게 안정적이다.
- 모델 간 성능 차이가 표준편차보다 작으면 그건 "더 나은 모델"이 아니라 노이즈일 수 있다.
- 이 규모(train 891 / test 418)의 대회에서는 LB 점수 몇 십 분의 일 차이로 방법을 우열 비교하는 것 자체가 큰 의미가 없다 — 검증 방법론의 정직함이 단발성 LB 숫자보다 중요하다.
