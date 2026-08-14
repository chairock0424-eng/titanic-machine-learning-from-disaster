# Titanic - Machine Learning from Disaster

Kaggle 입문 대회인 [Titanic: Machine Learning from Disaster](https://www.kaggle.com/c/titanic)를 분석하는 프로젝트.

전처리·EDA·모델링 전 과정을 그래프와 함께 정리한 보고서는 [`REPORT.md`](REPORT.md)에서 볼 수 있습니다.

## 데이터 받기

대회 규칙상 데이터는 저장소에 포함하지 않았습니다. 아래 방법으로 받아서 `data/` 폴더에 넣어주세요.

```
pip install kagglehub
python -c "import kagglehub; path = kagglehub.competition_download('titanic'); print(path)"
```

다운로드된 `train.csv`, `test.csv`, `gender_submission.csv`를 `data/` 폴더로 복사하면 됩니다.

## 실행

```
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook titanic_analysis.ipynb
```

## 진행 현황

- [x] 데이터 로드 및 중복/결측치 확인
- [x] 결측치 처리 (`Age`: Pclass·Sex 그룹 median, `Embarked`: 최빈값, `Cabin`: `HasCabin` 이진 피처, `Fare`: Pclass 그룹 median)
- [x] 이상치 확인 (IQR 기준) — 실제 생존 신호로 판단되어 제거하지 않음
- [x] 컬럼별 생존 분포 EDA (범주형 생존율, 연속형 분포 비교)
- [x] 파생 변수 및 상호작용 탐색 (`Title`, `FamilySize`/`IsAlone`, `Pclass` x `Sex`, 상관관계 히트맵)
- [x] EDA 결과를 반영한 파생 변수 생성 (`IsChild`, `FamilySizeGroup`, `FarePerPerson`, `Pclass_Sex`)
- [x] 범주형 인코딩 및 baseline 모델링 (LogisticRegression, RandomForest, GradientBoosting — 5-fold CV 비교)
- [x] Feature importance로 중복 파생 변수 정리 후 재비교, GridSearchCV로 하이퍼파라미터 튜닝
- [x] Kaggle 제출 및 리더보드 확인
  - 1차 튜닝(GradientBoosting, `max_depth=4`, `n_estimators=200`): CV 0.843 → **LB 0.7488** — CV·LB 갭이 커서 과적합으로 판단
  - 홀드아웃 검증 추가 + 보수적 그리드로 재튜닝(`max_depth=2`, `n_estimators=50`, `subsample=1.0`): CV 0.837 / 홀드아웃 0.793 → **LB 0.78229**로 개선
  - LogisticRegression / RandomForest / GradientBoosting 모두 동일하게 홀드아웃(178개) 검증 → LogisticRegression(`C=0.1`)이 홀드아웃 0.8212로 최고, 최종 모델로 선택했지만 실제로는 **LB 0.77272**로 오히려 하락 — 단일 178개 홀드아웃의 노이즈(±3%p대)에 낚인 것으로 판단
- [x] `TicketGroupSize`(동일 티켓 동승자 수), `Deck`(Cabin 첫 글자) 파생 변수 추가
- [x] 단일 홀드아웃 대신 **Repeated Stratified 5-Fold x 5회(25번 평가)**로 튜닝 안정화 + `VotingClassifier`(soft voting) 앙상블 비교

  | 모델 | Repeated CV 평균 | 표준편차 |
  |---|---|---|
  | LogisticRegression | 0.8251 | ±0.0267 |
  | RandomForest | 0.8294 | ±0.0195 |
  | GradientBoosting | 0.8316 | ±0.0212 |
  | **VotingEnsemble** | **0.8328** | ±0.0213 |

  VotingEnsemble이 가장 높아 최종 모델로 선택 (`submission.csv` 갱신). 표준편차가 다 ±0.02~0.03대라, 지난번 홀드아웃에서 봤던 "LogisticRegression이 확실히 낫다"는 차이는 이 노이즈 범위 안이었던 것으로 확인됨 → **LB 0.77511**

### 지금까지의 LB 스코어

| 시도 | 방법 | LB |
|---|---|---|
| 1 | GradientBoosting, 얕은 홀드아웃 없이 튜닝 (과적합) | 0.7488 |
| 2 | GradientBoosting, 홀드아웃 검증 + 보수적 그리드 | **0.78229** (최고) |
| 3 | LogisticRegression, 3모델 홀드아웃 비교 후 선택 | 0.77272 |
| 4 | VotingEnsemble, TicketGroupSize/Deck 추가 + Repeated CV | 0.77511 |

시도 2~4는 서로 0.96%p 안에 몰려 있는데, test.csv가 418행이라 정확도 추정치의 표준편차가 대략 ±2%p(95% 신뢰구간 ±4%p 안팎)다. 즉 시도 2·3·4는 **통계적으로 유의미한 차이가 아니라 노이즈 범위 안**이라고 보는 게 맞다. 시도 1만 확실히 더 나쁜 것(과적합)이고, 그 이후로는 어떤 모델을 골라도 "운"이 상당 부분을 좌우한다.

## 배운 점

- `GridSearchCV`의 `best_score_`는 여러 파라미터 조합 중 최고값을 고르는 과정에서 낙관적으로 부풀려질 수 있다. 작은 데이터셋(891행)에서는 CV 점수와 실제 리더보드 점수 사이 갭이 커질 수 있다.
- 트리 모델은 깊이(`max_depth`)와 estimator 수를 줄이는 것만으로도 과적합을 크게 줄일 수 있었다.
- **단일 80/20 홀드아웃(178개)으로 모델을 비교하는 건 위험하다.** 홀드아웃에서 가장 좋아 보였던 LogisticRegression이 실제 LB에서는 더 낮게 나왔다 — 표본이 작을수록 한 번의 분할 결과에 과도하게 의미를 부여하면 안 된다. Repeated CV처럼 여러 번 평가해서 평균과 표준편차를 함께 보는 게 훨씬 안정적이다.
- 모델 간 성능 차이가 표준편차보다 작으면(예: 0.825 vs 0.832, std ±0.02~0.03) 그건 "더 나은 모델"이 아니라 노이즈일 수 있다는 걸 항상 의심해야 한다.
- **test.csv 418행짜리 LB 점수 자체도 노이즈가 크다(±2~4%p).** 시도 2·3·4의 LB 점수가 1%p 안에 몰려있는 건 방법론의 우열이 아니라 표본 크기의 한계다. 이 규모의 대회에서 LB 점수 몇 십 분의 일 차이로 방법을 우열 비교하는 건 의미가 크지 않다.
