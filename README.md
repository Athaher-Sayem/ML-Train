# Machine learning practice

Notebooks from my machine learning and deep learning courses.

| Notebook | What it does | Result |
|---|---|---|
| [KNN](KNN.ipynb) | Predicts from census data whether somebody earns more than 50K a year, with K-Nearest Neighbors | 82% correct |
| [ML_Midterm](ML_Midterm.ipynb) | Explores the same data, then compares Logistic Regression with KNN | 85% correct for both |
| [DL_Midterm_Exam](DL_Midterm_Exam.ipynb) | Question sheet: clothes in Fashion-MNIST, in PyTorch | not filled in |
| [dl_final_exam_question](dl_final_exam_question.ipynb) | Question sheet: old Japanese characters in KMNIST, in PyTorch | not filled in |

For finished deep learning work, see [CNN_CIFAR_10](https://github.com/Athaher-Sayem/CNN_CIFAR_10).

## How it fits together

```mermaid
flowchart TD
    D[Census data] --> S[Split into training and test]
    S --> K[K-Nearest Neighbors]
    S --> L[Logistic Regression]
    K --> R[82% in KNN, 85% in ML_Midterm]
    L --> Q[85%]
    B[Always say 50K or less] --> Z[76%, the score to beat]
```

## How good are these results?

- 76% of the people in the data earn 50K or less. A model that always says "50K or less" is right 76% of the time, so 82% and 85% are smaller steps than they look.
- The models miss many high earners. Logistic Regression finds 60% of them, and KNN in the midterm finds 62%.
- In `KNN.ipynb`, the plot over k uses the test data. k should be chosen with cross-validation on the training data, as the last cell does.
- **Mistake in `ML_Midterm.ipynb`, question 3:** the code predicts working hours, but the saved scores (R² 0.36) are from an earlier run that predicted income as 0 or 1. Run again on the same public data, Linear Regression for working hours gives R² 0.19 and is wrong by 7.6 hours on average. `stratify=y` must be removed there, because some numbers of hours appear only once.

## Run it

Each notebook opens in Google Colab, or locally:

```bash
pip install notebook pandas scikit-learn seaborn kagglehub torch torchvision
jupyter notebook
```

`KNN.ipynb` downloads its data from [Kaggle](https://www.kaggle.com/datasets/wenruliu/adult-income-dataset). `ML_Midterm.ipynb` expects an `adult_income.csv` next to it. It is the same data, but the column names differ, for example `education-num` and `sex`.
