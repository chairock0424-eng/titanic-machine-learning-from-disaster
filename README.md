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
- [x] `submission.csv` 생성 (GradientBoosting, CV accuracy 0.843)
- [ ] Kaggle 제출 및 리더보드 확인
