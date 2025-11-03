# 💳 Credit Card Fraud Detection using Business Cost Optimization  

## 📌 Project Overview  
Credit card fraud is rare but highly costly, making early and accurate detection critical. This project applies **Machine Learning and Business Cost Optimization** to detect fraudulent transactions while minimizing the financial impact of fraud.  

The notebook explores a real-world credit card dataset, applies **EDA, feature engineering, and advanced ML techniques**, and integrates **business cost analysis** to align fraud detection with financial outcomes rather than accuracy alone.  

---

## 🛠️ Tools & Technologies  

- **Python** (Pandas, NumPy, Scikit-learn, Imbalanced-learn, Matplotlib, Seaborn, SHAP).
    
- **Machine Learning Models**: Logistic Regression, Random Forest, XGBoost, CatBoost.
    
- **Techniques**: SMOTE, Threshold Tuning, Cost Optimization, SHAP Analysis.
    
- **Jupyter Notebook** for interactive exploration.  

---

## 📂 Dataset  
- Real-world anonymized credit card transaction dataset.
    
- Features **V1–V28** are PCA components, ensuring privacy while retaining fraud patterns.
    
- Extremely **imbalanced data** (fraud ≪ non-fraud).  



# Credit Card Fraud Detection — Business Cost Optimization

**Goal:** Detect fraudulent credit-card transactions and minimize expected business loss by optimizing model selection, sampling strategy (SMOTE), and decision threshold using a cost-sensitive evaluation function.

---

## 🧩 1. Problem Statement & Business Relevance

**Problem:** Credit-card fraud is rare but costly — fraud events are a tiny fraction of transactions yet generate outsized monetary losses. Standard accuracy metrics are misleading on imbalanced data; the business cares about minimizing **real dollar loss** (missed frauds × cost per missed fraud + false alarms × cost per false alarm).


**Why it matters:** A model that reduces expected fraud losses (even at the expense of more manual reviews) saves money, protects customers, and reduces chargebacks. This project explicitly translates classification outcomes into expected monetary cost and picks model + threshold to minimize that cost.

---

## ⚙️ 2. Approach & Model Selection Rationale

**Dataset & split**

- Features used: engineered transaction features (Time, Amount excluded from X), ~38 feature columns.
  
- Train/Test split: **Train = 199,364 rows**, **Test = 85,443 rows**.
  
- Fraud rate: **~0.1786%** in train/test (extreme class imbalance).

**Preprocessing & sampling**

- Standard numeric scaling for models that need it (Logistic Regression).
  
- **SMOTE** applied to training set to synthesize minority class examples for selected experiments (RF+SMOTE, etc.).
  
- Class weighting used for baseline models (e.g., `class_weight='balanced'` for Logistic Regression and Random Forest).

**Models evaluated**

- **Logistic Regression** (class_weight='balanced') — interpretable baseline.
  
- **Random Forest** (class_weight='balanced') — robust tree baseline.
  
- **XGBoost** (scale_pos_weight tuned for imbalance).
  
- **CatBoost** (default tuned iterations for trees).
  
- Model hyperparameter tuning and threshold search applied to reduce business cost.

**Business-cost driven evaluation**

- Custom cost function: `Cost = COST_FN * FN + COST_FP * FP` with example parameters `COST_FN=500` (missed fraud) and `COST_FP=5` (false alarm).
  
- For SMOTE + RF, the notebook performs **threshold tuning** across probability thresholds to pick the threshold that minimizes business cost on the test set.

**Explainability**

- **SHAP** used to explain the best model (RF + SMOTE tuned), showing top drivers of fraud and supporting actionable insights for analysts.

**Why this pipeline?**

- Tree ensembles capture complex patterns in transaction data; SMOTE addresses extreme imbalance to let models learn fraud signals; crucially, optimizing the decision threshold on business cost—not default 0.5—aligns ML output with company objectives.

---

## 📊 3. Results & Business Impact (Metrics)

**Key dataset numbers**

- Train shape: **199,364 rows**
    
- Test shape: **85,443 rows**
    
- Fraud ratio (train/test): **~0.001786 (~0.18%)**

**Representative performance (not raw accuracy)**

- Accuracy is extremely high (~99.95%) but **misleading** due to imbalance.
  
- Business cost was computed for all baseline and tuned models.
  
- **Notebook conclusion:** RF + SMOTE (with threshold tuned for business cost) achieved the **lowest estimated business cost (~6,265)** (noted in notebook conclusion). Other models (LogReg, XGBoost, CatBoost) performed well on typical ML metrics but had higher estimated business cost under the chosen cost function.

**Confusion & cost example**

- Use-case demonstrates that **minimizing expected dollar loss** is the correct optimization objective. For example, reducing a few false negatives (missed frauds) can outweigh many false positives because the monetary cost per missed fraud is high.

**Business impact summary**

- By tuning threshold for cost, the solution reduces expected monetary loss compared to a standard thresholding strategy. The SHAP analysis reveals which features drive decisions — enabling targeted fraud rules and manual-review prioritization that further reduce loss.

---

## 🚧 4. Challenges & Learnings

### Challenges

- **Extreme class imbalance (0.18% fraud):** standard metrics (accuracy) are not informative; models must be evaluated by business cost and per-class metrics (precision/recall for fraud).
    
- **Synthetic sampling trade-offs:** SMOTE improves model sensitivity to fraud but can increase false positives — thresholding must adjust to business tolerance for false alarms.
  
- **Metric choice & calibration:** probability calibration and correct probability-based thresholding are essential for cost optimization.
    
- **Explainability & trust:** tree models are easier to explain with SHAP; neural/text approaches (if used) would need surrogate explainers.

### Learnings

- **Business-first evaluation works:** optimizing threshold by expected-dollar cost leads to different model choices than optimizing AUC alone.
    
- **SMOTE + threshold tuning is effective** for this dataset: in your run, RF + SMOTE (tuned) minimized business cost.
    
- **SHAP adds operational value** by surfacing the features that most influence fraud predictions — useful for analyst triage and rule-setting.

---

## 🚀 5. Scalability & Deployment Plan

**Artifact & preprocessing**

- Store: model binary, scaler, feature-order vector, SHAP explainer metadata. Ensure reproducible environment and training seed.

**Serving modes**

- **Real-time scoring:** low-latency API (FastAPI) that runs same preprocessing + model → returns probability + top-k SHAP features for analyst review.
    
- **Batch scoring:** bulk scoring for nightly risk dashboards and manual review queues.

**Decision framework**

- Score → apply tuned threshold (business-optimized) → actions: Auto-block (high prob), Manual review (medium prob), Approve (low prob).

**Monitoring**

- **Model metrics:** recall@k for fraud, precision, FPR, and the business-cost metric in production windows.
    
- **Data drift:** monitor distribution of key features and PSI for predictors.
   
- **Operational:** latency, throughput, error rates for the scoring service.

**Retraining triggers**

- Significant drop in recall or increase in business cost, data drift detection, or label distribution shift — schedule retrain or trigger human review.

**Optimization for cost**

- Use light-weight model variants for high-volume scenarios (quantized RF / limited-tree ensembles). Consider leaderboard approach with a fast filter for obvious non-fraud and a heavier model for suspicious transactions.

---

## 🧭 Quick Repro Tips & Business Takeaways

- **Use cost-aware evaluation** (business_cost function) to pick models and thresholds — this aligns model behavior with company KPIs.
   
- **Report per-threshold cost** and show trade-offs: dollars saved vs manual-review volume.
    
- **Add probability calibration** (Platt scaling / isotonic) before threshold tuning to ensure probabilities are reliable.
    
- **Use SHAP** in the production pipeline for per-decision explanations sent to reviewers.
    
- **Document assumptions**: COST_FN and COST_FP values must be set through stakeholder discussions and sensitivity analysis.


**Business takeaway:** For rare, high-cost fraud events, the best model is the one that minimizes expected dollar loss — not the one with the best AUC. Your notebook demonstrates a practical pipeline (SMOTE + RF + threshold tuning + SHAP) that produces measurable cost improvements and operationally interpretable decisions.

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

- **SHAP analysis** explains key drivers of fraud predictions.
    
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
