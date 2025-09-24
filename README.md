# 💳 Credit Card Fraud Detection using Business Cost Optimization  

## 📌 Project Overview  
Credit card fraud is rare but highly costly, making early and accurate detection critical. This project applies **Machine Learning and Business Cost Optimization** to detect fraudulent transactions while minimizing the financial impact of fraud.  

The notebook explores a real-world credit card dataset, applies **EDA, feature engineering, and advanced ML techniques**, and integrates **business cost analysis** to align fraud detection with financial outcomes rather than accuracy alone.  

---

## 🛠️ Tools & Technologies  
- **Python** (Pandas, NumPy, Scikit-learn, Imbalanced-learn, Matplotlib, Seaborn, SHAP)  
- **Machine Learning Models**: Logistic Regression, Random Forest, XGBoost, CatBoost  
- **Techniques**: SMOTE, Threshold Tuning, Cost Optimization, SHAP Analysis  
- **Jupyter Notebook** for interactive exploration  

---

## 📂 Dataset  
- Real-world anonymized credit card transaction dataset  
- Features **V1–V28** are PCA components, ensuring privacy while retaining fraud patterns  
- Extremely **imbalanced data** (fraud ≪ non-fraud)  

### Preprocessing Steps:  
- Duplicate handling (kept fraud duplicates, removed non-fraud duplicates)  
- Outlier analysis & retention (frauds are rare, so anomalies are informative)  
- Feature engineering:  
  1. Transaction size normalization (log, z-scores)  
  2. Time-based features (hour, day, night flag)  
  3. Anomaly scores (Isolation Forest, rarity)  
  4. Feature interactions  

---

## 📊 Key Insights  
- Fraudulent transactions exhibit different behavioral/statistical patterns from normal ones.  
- Top features identified via **KS test** and feature importance metrics.  
- PCA visualization shows subtle clustering of fraudulent vs non-fraudulent transactions.  
- Class imbalance addressed with **SMOTE oversampling**.  

---

## 🤖 Modelling & Results  
- **Baseline Models**: Logistic Regression, Random Forest, XGBoost, CatBoost  
- **Evaluation Metric**: **Business Cost (false negatives = very costly, false positives = smaller cost)**  

### 📈 Results:  
- Logistic Regression → High cost (~266,940) due to linear limitations  
- Random Forest → 15,520  
- XGBoost → 10,550  
- CatBoost → 13,025  
- **Random Forest + SMOTE + Threshold Tuning** → **Lowest cost (~6,265)**  

### 🔍 Interpretability:  
- **SHAP analysis** explains key drivers of fraud predictions  
- Visualized how each feature impacts model predictions (fraud vs non-fraud)  

---

## 🚀 Impact  
This project demonstrates how fraud detection can be optimized for **business objectives**:  
- Minimizing monetary loss rather than maximizing accuracy.  
- Providing interpretability to build trust in AI systems.  
- Helping financial institutions **reduce fraud costs by 60–70%** with optimized ML pipelines.  

---

## 📈 Sample Visuals  
- Fraud vs Non-Fraud distribution  
- Outlier analysis plots  
- PCA visualizations  
- SHAP summary plots  
- Cost comparison charts across models  
