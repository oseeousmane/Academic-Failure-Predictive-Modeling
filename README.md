# 🎓 Student Dropout Prediction: Machine Learning for Education

## 📌 Context & Objective
Predicting student failure or dropout rates is a critical challenge for educational institutions. The goal of this project is to build a predictive model capable of identifying at-risk students early in their academic journey, allowing for proactive pedagogical interventions.

This project focuses on **binary classification** (Pass/Fail) based on academic performance, demographic factors, and behavioral data.

## 🛠️ Tech Stack & Tools
* **Data Manipulation & EDA:** Pandas, NumPy, Matplotlib, Seaborn
* **Machine Learning:** Scikit-Learn, LightGBM / XGBoost
* **Model Explainability (XAI):** SHAP
* **Environment:** Jupyter Notebook, Python 3.10+

## 📁 Project Structure

```
.
├── 01_data/                        # Raw and processed datasets
│   ├── student_habits_performance_final.csv
│   ├── X_train_final.csv
│   ├── X_test_final.csv
│   ├── y_train_final.csv
│   ├── y_test_final.csv
│   └── data_description.md
│
├── 02_notebooks/                   # Jupyter Notebooks
│   ├── 01_EDA_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_modelisation.ipynb
│   └── 04_interpretation_rapport.ipynb
│
├── 03_models/                      # Serialized trained models
│   ├── student_failure_model_champion.pkl
│   └── preprocessor_pipeline.pkl
│
├── 04_rapport/                     # Reports and documentation
│   └── Rapport groupe 7 prediction echec universitaire.docx
│
├── app.py                          # Streamlit demo application
├── extract_metrics.py              # Model metrics extraction script
├── metrics_output.txt              # Exported model performance metrics
└── README.md
```

## ⚙️ Methodology
1. **Exploratory Data Analysis (EDA):** Identifying data distributions, missing values, and correlations between student behavior and academic success.
2. **Feature Engineering:** Creating new indicators (e.g., absenteeism rate, average grade progression).
3. **Handling Imbalanced Data:** Applying techniques like SMOTE or class weighting (student failure is often a minority class).
4. **Modeling & Tuning:** Training multiple classifiers (Logistic Regression, Random Forest, Gradient Boosting) and optimizing hyperparameters.
5. **Evaluation:** Prioritizing **Recall** and **F1-Score** over Accuracy to minimize false negatives (failing to identify an at-risk student).

## 📊 Key Results & Insights
* **Best Model:** `[Nom du modèle, ex: LightGBM Classifier]`
* **Performance:** Achieved an F1-Score of `[X]%` and an AUC-ROC of `[X]%`.
* **Explainability:** Using SHAP, the top 3 features influencing student failure were identified as:
  1. `[Variable 1, ex: Taux d'absentéisme]`
  2. `[Variable 2, ex: Notes du premier semestre]`
  3. `[Variable 3, ex: Participation en classe]`

## 🚀 How to Run the Project
1. Clone the repository:
   ```bash
   git clone https://github.com/oseeousmane/Academic-Failure-Predictive-Modeling.git
   cd Academic-Failure-Predictive-Modeling
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Jupyter Notebook located in the `02_notebooks/` directory.
4. (Optional) Launch the Streamlit demo app:
   ```bash
   streamlit run app.py
   ```
