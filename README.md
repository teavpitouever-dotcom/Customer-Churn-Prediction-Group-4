# Customer Churn Prediction

## 1. Project Overview

This project aims to predict customer churn in the telecommunications industry using Machine Learning techniques. The project will develop and compare multiple classification models to identify customers who are likely to leave the company.

## 2. Business Question

How can a telecommunications company identify customers who are likely to churn and use this information to improve customer retention?

## 3. Project Objective

The objective of this project is to build, evaluate, and compare different Machine Learning models to predict customer churn. The results will help the company identify high-risk customers and support better customer retention strategies.

## 4. Dataset

- **Dataset Name:** IBM Telco Customer Churn
- **Dataset Source:** Kaggle
- **Dataset Link:** [IBM Telco Customer Churn Dataset](https://www.kaggle.com/code/danishmubashar/telco-customer-churn-80-accuracy)
- **Target Variable:** `Churn`

The dataset contains customer information, services, account details, and billing information.

## 5. Project Structure

```text
IBM-customer-churn-prediction/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   └── processed/
│       ├── train.csv
│       └── test.csv
├── notebooks/
│   ├── 01_eda_preprocessing.ipynb
│   ├── 02_dummy_baseline_model.ipynb
│   ├── 03_seng_kudoum_logistic_regression.ipynb
│   ├── 04_pav_ratanak_decision_tree.ipynb
│   ├── 05_soun_sikanun_random_forest.ipynb
│   ├── 06_teav_pitou_svm.ipynb
│   ├── 07_out_vichet_knn.ipynb
│   └── 08_comparison.ipynb
├── results/
│   ├── seng_kudoum_logistic_regression.csv
│   ├── pav_ratanak_decision_tree.csv
│   ├── soun_sikanun_random_forest.csv
│   ├── teav_pitou_svm.csv
│   └── out_vichet_knn.csv
├── models/
│   └── best_model.joblib
├── app/
│   ├── app.py
│   └── app_screenshot.png
└── slides/
    └── Customer Churn Prediction.pdf
```

## 6. How to Run the Notebooks

### Step 1: Clone the Repository

```bash
git clone https://github.com/teavpitouever-dotcom/IBM-customer-churn-prediction.git
cd IBM-customer-churn-prediction
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Prepare the Dataset

Download the IBM Telco Customer Churn dataset from the source link provided above.

Place the original dataset inside:

`data/raw/`

### Step 4: Open the Notebooks

Open the project using VS Code or Jupyter Notebook.

Run the notebooks in the following order:

1. `01_eda_preprocessing.ipynb` — Exploratory Data Analysis and preprocessing.
2. Individual Machine Learning model notebooks — Model development and evaluation by each team member.
3. `03_comparison.ipynb` — Compare all five Machine Learning models and identify the recommended model.

Each notebook must run from top to bottom without errors using Restart and Run All.

## 7. Demo Application

The project includes a demo application built with Streamlit. It lets users enter customer information and get a churn prediction from the trained Logistic Regression model.

### Features

- **Single customer prediction:** enter a customer's profile, account, services and contract details to get the churn probability, a risk level (low, medium or high), the main factors behind the result, and suggested retention actions.
- **Batch prediction:** upload a CSV file of customers to score them all at once, then download the results. The file does not need a `Churn` column, because that is what the model predicts.
- **Example profiles:** load a ready-made customer from the sidebar to try the app quickly.

### How to Run

## Demo Application

The project includes a Streamlit demo application. Users can enter customer information and get a churn prediction from the trained Logistic Regression model, or upload a CSV file to score many customers at once.

### How to Run (from the GitHub ZIP)

**1. Download and extract**

On the GitHub page, click **Code → Download ZIP**, then right-click the downloaded file and choose **Extract All**. This creates a folder named `Customer-Churn-Prediction-Group-4-main`.

**2. Install Python**

Install Python 3.10 or newer from https://www.python.org/downloads/. On the first installer screen, tick **"Add python.exe to PATH"**.

**3. Open a terminal in the project folder**

Open the extracted `Customer-Churn-Prediction-Group-4-main` folder (the one that contains `requirements.txt`). Click the folder's address bar, type `powershell`, and press Enter.

**4. Install the dependencies**

```
python -m pip install -r requirements.txt
```

**5. Start the app**

```
python -m streamlit run app/app.py
```

The app opens in your browser at `http://localhost:8501`. If it does not, open that address yourself. To stop the app, press `Ctrl+C` in the terminal.

> **macOS / Linux:** use `python3` instead of `python`.

### How to Use

**Single customer**
1. (Optional) Choose an example profile in the sidebar and click **Load this example**.
2. Fill in the customer details.
3. Click **Predict churn risk** to see the churn probability, risk level, main factors and suggested retention actions.

**Batch (CSV)**
1. Open the **Upload CSV (batch)** tab and download the sample file if needed.
2. Upload a CSV with the customer columns shown on the page. A `Churn` column is not needed.
3. Review the scored table and download the predictions.

### Troubleshooting

| Problem | Fix |
|---|---|
| `pip` or `streamlit` is not recognized | Use `python -m pip ...` and `python -m streamlit ...` as shown above |
| `FileNotFoundError` for `best_model.joblib` | Run the command from the project folder and keep the folder structure unchanged |
| Version warning or error when loading the model | Run `python -m pip install -r requirements.txt` to install the exact `scikit-learn` version the model was trained with |

### Demo Screenshot


![app_screenshot.png](app_screenshot.png)

*Figure 1: Customer Churn Prediction Demo Application.*

## 8. Team Members and Contributions

| Name | GitHub Username | Algorithm | Notebook | Shared Tasks |
|---|---|---|---|---|
| Seng Kudoum | sengkudoum-bit | Logistic Regression | `02_seng_kudoum_logistic_regression.ipynb` | EDA and preprocessing, introduction, demo app, slides|
| Pav Ratanak | ratanakPav | Decision Tree | `02_pav_ratanak_decision_tree.ipynb` | Data cleaning,EDA and preprocessing, data collection, feature engineering, sildes |
| Soun Sikanun | sikanun3-code | Random Forest | `02_soun_sikanun_random_forest.ipynb` | Feature engineering,EDA and preprocessing, dataset, slides |
| Teav Pitou | teavpitouever-dotcom | Support Vector Machine (SVM) | `02_teav_pitou_svm.ipynb` | Model evaluation and comparison,EDA and preprocessing, comparison each model, spliting data, recommendations, slides  |
| Out Vichet | Vichetgrande10-alt | K-Nearest Neighbors (KNN) | `02_out_vichet_knn.ipynb` | Demo application and presentation,EDA and preprocessing, tran/test data, encoding, slides |

*GitHub usernames and shared tasks will be updated according to the team's actual contributions.*

## 9. Results Summary

Model evaluation results will be added after training and testing all five Machine Learning models.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.7417 | 0.5087  | 0.7861 | 0.6176 | 0.8404 |
| Decision Tree | 0.7452 | 0.5131 | 0.7834 | 0.6201 | 0.8339 |
| Random Forest | 0.7516 | 0.5212 | 0.7888 | 0.6277 | 0.843 |
| SVM | 0.7942 | 0.6579 | 0.4679 | 0.6200 | 0.7952 |
| KNN | 0.7736 | 0.5753 | 0.5615 | 0.5683 | 0.8274 |

### Recommended Model

The recommended model will be selected based on the evaluation results and business objectives, especially its ability to identify customers who are likely to churn.

### Business Recommendation

The company can use the recommended model to identify high-risk customers and prioritize customer retention strategies, such as personalized offers, improved customer support, and contract incentives.

## 10. AI Tools Used

| AI Tool | Purpose |
|---|---|
| ChatGPT & Claud | Project guidance, understanding Machine Learning concepts, debugging assistance, and README documentation |

The team will disclose AI assistance honestly. All AI-generated suggestions will be reviewed, verified, and understood by the team members.

## 11. Commit and Contribution Rules

- Each member must commit their own notebook and results file using their own GitHub account.
- Each member must make at least three meaningful commits on different days.
- Members must commit regularly throughout the project. Do not upload all work on the last day.
- Commit messages must clearly describe the work completed.
- Avoid vague commit messages such as `update` or `final`.
- Use meaningful commit messages such as:
  - `Add Logistic Regression baseline model`
  - `Tune SVM using grid search on C and gamma`
  - `Evaluate Random Forest using F1-score and ROC-AUC`
- In shared notebooks, write in Markdown cells who completed each part.
- Every notebook must run from top to bottom without errors using Restart and Run All.
- The lecturer will check the GitHub commit history to verify individual contributions.
- A member with no commits of their own will receive zero for the individual GitHub criterion.

## 12. Tools and Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
- Streamlit
- Git and GitHub

## 13. Presentation

The final presentation slides will be available in:

`Customer Churn Prediction.pdf`

