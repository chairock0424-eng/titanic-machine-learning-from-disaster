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
