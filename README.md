# Titanic - Machine Learning from Disaster

Kaggle 입문 대회인 [Titanic: Machine Learning from Disaster](https://www.kaggle.com/c/titanic)를 분석하는 프로젝트.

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
- [x] LogisticRegression / RandomForest / GradientBoosting 모두 동일하게 홀드아웃 검증

  | 모델 | Train-CV | 홀드아웃 | 갭 |
  |---|---|---|---|
  | LogisticRegression | 0.8287 | **0.8212** | 0.0075 |
  | RandomForest | 0.8372 | 0.8101 | 0.0271 |
  | GradientBoosting | 0.8371 | 0.7933 | 0.0438 |

  CV만 보면 트리 계열이 근소 우위였지만 홀드아웃 기준으로는 LogisticRegression(`C=0.1`)이 가장 높고 갭도 가장 작아 최종 모델로 선택 (`submission.csv` 갱신)

## 배운 점

- `GridSearchCV`의 `best_score_`는 여러 파라미터 조합 중 최고값을 고르는 과정에서 낙관적으로 부풀려질 수 있다. 작은 데이터셋(891행)에서는 특히 CV 점수와 실제 리더보드 점수 사이 갭이 커질 수 있으므로, 튜닝에 쓰지 않은 홀드아웃 세트로 별도 검증하는 게 도움이 된다.
- 트리 모델은 깊이(`max_depth`)와 estimator 수를 줄이는 것만으로도 과적합을 크게 줄일 수 있었다.
- 이 데이터 규모(891행)에서는 단순한 LogisticRegression이 트리 앙상블보다 CV-홀드아웃 갭이 작고 일반화가 더 잘 됐다. 모델을 CV 점수만으로 고르지 말고 홀드아웃/실제 제출 결과까지 함께 봐야 한다.
