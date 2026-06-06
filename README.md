# Credit Risk Modeling Using Machine Learning

An end-to-end Data Science and Machine Learning project focused on building a credit scoring model to predict whether a credit applicant represents a **GOOD** (low risk) or **BAD** (high risk) credit hazard. The project covers data cleaning, Exploratory Data Analysis (EDA), feature engineering, hyperparameter tuning of multiple tree-based models, and deployment through an interactive web application built with Streamlit.

---

## 🚀 Project Workflow

1. **Exploratory Data Analysis (EDA)**: Thorough univariate and bivariate analysis using Pandas, Matplotlib, and Seaborn. Checked feature distributions, managed missing values, and calculated correlation matrices.
2. **Feature Engineering & Preprocessing**: Handling class imbalances, extracting key categorical characteristics, and encoding string objects using Scikit-Learn’s `LabelEncoder`.
3. **Machine Learning Modeling**: Trained and evaluated several tree-based classifiers:
   - Decision Tree Classifier
   - Random Forest Classifier
   - Extra Trees Classifier
   - XGBoost Classifier
4. **Hyperparameter Tuning**: Automated search of parameter spaces with 5-fold cross-validation using `GridSearchCV`.
5. **Model Serialization**: Exported the best performing model (`ExtraTreesClassifier`) and categorical mappings into `.pkl` (pickle) binaries via `joblib`.
6. **Web Application Deployment**: Created a complete frontend UI via **Streamlit** to collect live applicant details and deliver real-time risk predictions.

---

## 📊 Dataset Insights

The project utilizes the classic **German Credit Risk Dataset**. 
- **Observations**: 1,000 entries (reduced to 520 entries after dropping columns with unresolvable missing profiles in financial balances).
- **Target Feature (`Risk`)**: 
  - `1` / `Good`: Represents a low-risk borrower profile.
  - `0` / `Bad`: Represents a high-risk borrower profile.
- **Predictive Attributes**: `Age`, `Sex`, `Job` score, `Housing` status, `Saving accounts`, `Checking account`, `Credit amount`, and loan `Duration` (months).

---

## 🤖 Models & Performance Summary

To combat severe class imbalance in the training set, relevant classifiers were configured with `class_weight='balanced'`. 

- **Decision Tree Accuracy**: ~58.0%
- **Random Forest Accuracy**: ~61.0%
- **Extra Trees Classifier (Best Model)**: **~66.6%**
- **XGBoost Accuracy**: ~63.0%

The **Extra Trees Classifier** achieved top performance by minimizing variance and preventing over-fitting through highly randomized splits across tabular sub-trees.

---

## 💻 Streamlit Web Interface

The app reads custom binary encoders and model parameters to construct a fully reactive inference engine.

### Live Predictions Check:
- **Low Risk Output**: Providing a rich profile (e.g., high saving accounts, short tenure, self-owned asset profiles) yields a green **GOOD** evaluation.
- **High Risk Output**: Spiking requested loan funds (`Credit amount`) or pushing up `Duration` metrics shifts the predictive engine directly into a red **BAD** high-risk marker.



