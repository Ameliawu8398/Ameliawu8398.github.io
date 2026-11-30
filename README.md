# Machine Learning Prediction of Xenon Adsorption in Nanoporous Materials

### A Comparative Study of Random Forest and Gradient Boosting Regression

**EEL 6843 — Final Project**  
**Yuxuan Wu**  
Department of Materials Science and Engineering, University of Florida

> **Project status:** Core analysis completed on a public 1,000-material hMOF sample (November 29, 2026). This project uses public simulation-derived data only. Gaussian Process Regression is proposed as a future extension, not a completed benchmark.

**[Open the presentation-ready Jupyter Notebook](./6843final.ipynb)**

## 1. Overview and Research Questions

### 1.1 Background and motivation

Xenon (Xe) and krypton (Kr) are noble gases with similar physical properties, making their separation challenging. Selective adsorption by nanoporous materials offers a potential route to gas capture and separation. Pore geometry, framework chemistry, and host–guest interactions influence adsorption behavior [2–4].

High-throughput molecular simulations provide adsorption labels for many candidate materials, but training machine-learning (ML) surrogates can enable faster retrospective prediction. This project examines whether a **small set of structural descriptors** predicts **Xe component uptake in an Xe/Kr mixture** using publicly available simulated data from MOFX-DB [1, 2].

### 1.2 Research questions

1. Can Random Forest (RF) and Gradient Boosting (GB) predict simulated Xe uptake using five structural descriptors?
2. How well do the two models generalize to **previously unseen MOF identifiers**?
3. Which descriptors are most relevant for prediction, and where do the models show systematic errors?

**Scope:** This analysis predicts **Xe uptake**, not adsorption energy or Xe/Kr selectivity. High Xe uptake alone does **not** establish high Xe/Kr separation performance.

## 2. Dataset

### 2.1 Public data source and physical conditions

**Source:** [MOFX-DB — Download Databases](https://mof.tech.northwestern.edu/databases), hMOF collection [1]. The original Xe/Kr adsorption data originate from published GCMC simulations [2]. The notebook accesses the database using the public client, caches the parsed records, and retains the **Xe species-specific uptake** rather than total Xe+Kr adsorption.

| Dataset property | Value in the completed run |
|---|---|
| Materials | **1,000 distinct hypothetical MOFs** |
| Data records | **1,000**; one record per MOF |
| Structural descriptors | **5** |
| Temperature | **273 K** |
| Total gas pressure | **1 bar** |
| Xe mole fraction in gas mixture | **0.2** (Kr fraction 0.8) |
| Prediction target | **Simulated Xe component uptake (mmol/g)** |
| Original computational method | **GCMC** [2] |

These are **simulation-derived labels**, not new measurements or new GCMC simulations performed for this course project. The initial 1,000-record subset may not represent the full hMOF collection.

### 2.2 Input features and target

| Column | Description |
|---|---|
| `void_fraction` | Accessible void-space fraction |
| `surface_area_m2g` | Gravimetric surface area (m²/g) |
| `surface_area_m2cm3` | Volumetric surface area (m²/cm³) |
| `pld_A` | Pore Limiting Diameter (Å) |
| `lcd_A` | Largest Cavity Diameter (Å) |
| **`xe_uptake_mmol_g`** | **Regression target, Xe component uptake (mmol/g)** |

`material_id` is retained for group-aware partitioning but not used as a predictor. Pressure, temperature, and Xe mole fraction are fixed in the chosen subset and are **not** trained as varying features.

## 3. Exploratory Data Analysis (EDA)

### 3.1 Data quality and descriptive statistics

After filtering, the completed analysis contains 1,000 unique MOFs and no repeated material identifiers. The five selected numeric descriptor columns contain 1,000 values each in this run. Xe uptake summary:

| Statistic | Xe uptake (mmol/g) |
|---|---:|
| Mean | **1.3459** |
| Median | **0.9068** |
| Standard deviation | **1.2045** |
| Minimum | **0.0000** |
| Maximum | **6.2542** |

### 3.2 Distribution of Xe uptake
![Xe uptake distribution](./1.png)

### 3.3 Correlations and nonlinear trends

![Correlation Heatmap](./2.png)

**Figure 2.** Pearson correlation analysis shows modest negative associations between Xe uptake and `pld_A` (**r ≈ −0.39**) and `lcd_A` (**r ≈ −0.36**). `void_fraction` and `surface_area_m2g` are strongly correlated (**r ≈ 0.93**), illustrating descriptor collinearity. Correlation does not imply causation.

![Pore Diameter vs. Xe Uptake](./3.png)

## 4. Data Preprocessing

1. Retrieve MOF structural descriptors and identify the **Xe component**, not mixture-total uptake.
2. Check physical conditions, units, gas composition, IDs, invalid targets, duplicate materials, and descriptor availability.
3. Keep one physically consistent record per material at the chosen conditions (273 K, 1 bar, 20% Xe).
4. Split by material ID using `GroupShuffleSplit` with `random_state=42`; **800 training** and **200 held-out test** materials.
5. Use median imputation within each scikit-learn pipeline. No test-derived preprocessing statistics are learned.

Because each selected material occurs only once, grouped partitioning reduces to disjoint material records here, but the group-aware approach remains useful if additional isotherm conditions are added later.

## 5. Machine Learning Models

Two baseline tree-ensemble regression models were trained using the same features and train/test split.

### 5.1 Random Forest Regression (RF)

RF aggregates predictions from multiple randomized decision trees, capturing nonlinear interactions among textural descriptors.

**Baseline parameters:** `n_estimators=200`, `min_samples_leaf=2`, `random_state=42`.

### 5.2 Gradient Boosting Regression (GB)

GB constructs decision trees sequentially to reduce errors from the existing ensemble.

**Baseline parameters:** `n_estimators=180`, `learning_rate=0.05`, `max_depth=3`, `random_state=42`.

### 5.3 Gaussian Process Regression (GPR) — optional extension

The completed results below are for **RF and GB only**. The enhanced Notebook provides an **opt-in** GPR demonstration with feature scaling and a fixed Matern kernel; this was **not included in the reported benchmark**. Its uncertainty estimates would require additional assessment before being interpreted as calibrated confidence intervals.

## 6. Hyperparameter Tuning and Validation

### 6.1 Cross-Validation Strategy

To evaluate model generalization and optimize hyperparameters, **3-fold GroupKFold cross-validation** was applied to the training dataset.

The dataset was divided into **800 training MOFs and 200 held-out test MOFs**. Hyperparameter tuning was performed exclusively on the training set to avoid data leakage.

The primary optimization metric was **Mean Absolute Error (MAE)**.

### 6.2 Hyperparameter Optimization

GridSearchCV was used to identify suitable hyperparameter combinations for Random Forest and Gradient Boosting.

The following parameters were investigated:

| Model | Hyperparameters | Search Values |
|---|---|---|
| Random Forest | `n_estimators` | 100, 200 |
| Random Forest | `min_samples_leaf` | 1, 2, 4 |
| Gradient Boosting | `n_estimators` | 120, 180 |
| Gradient Boosting | `learning_rate` | 0.03, 0.05, 0.1 |

The best parameters were selected based on the lowest cross-validation MAE within the tested parameter grid.

### 6.3 Hyperparameter Tuning Results

| Model | Baseline CV MAE | Tuned CV MAE | Improvement |
|---|---:|---:|---:|
| Random Forest | 0.4332 | 0.4332 | 0.0000 |
| Gradient Boosting | 0.4683 | **0.4645** | **0.0038** |

*All MAE values are reported in mmol/g.*

![Hyperparameter Tuning Comparison](./8.png)

Comparison of baseline and tuned model performance using cross-validation MAE. Lower values indicate better predictive performance.

### 6.4 Discussion of Tuning Results

Hyperparameter tuning resulted in only a modest improvement in model performance.

For Random Forest, the cross-validation MAE remained approximately 0.4332 mmol/g, indicating that the baseline configuration already performed well within the tested search space. For Gradient Boosting, the cross-validation MAE decreased from 0.4683 to 0.4645 mmol/g. The best configuration used 120 estimators and a learning rate of 0.1.

Overall, the results suggest that further improvements may require additional material descriptors, larger or more representative datasets, or alternative machine-learning approaches.

The held-out test results reported in Section 7 correspond to the original baseline models. Hyperparameter tuning results are reported separately to distinguish cross-validation performance from test performance.

## 7. Results and Model Evaluation

### 7.1 Held-out test results

| Model | MAE (mmol/g) ↓ | RMSE (mmol/g) ↓ | R² ↑ |
|---|---:|---:|---:|
| **Random Forest** | **0.4027** | 0.6146 | 0.7711 |
| **Gradient Boosting** | 0.4182 | **0.6060** | **0.7774** |

Both models predict Xe uptake with test R² values near 0.77. GB performs slightly better by RMSE and R², while RF has lower MAE and train-only CV MAE. These small differences do **not** establish a statistically significant ranking.

![Predicted vs. Actual](./4.png)

**Figure 4.** Predicted versus actual uptake. The dashed diagonal denotes perfect prediction. Some high-uptake materials are underpredicted.

![Model Comparison](./5.png)

**Figure 5.** RMSE comparison on the held-out test set; lower is better.

### 7.2 Permutation feature importance

![Feature Importance](./6.png)


### 7.3 Residual analysis

![Residual Analysis](./7.png)

## 8. Discussion

The results support a proof of concept for predicting simulated Xe uptake from simple structural descriptors. The modest negative linear relationships between uptake and pore diameter are compatible with pore-geometry relevance, yet nonlinearity, collinearity, and unobserved framework chemistry prevent a direct causal interpretation. Predictive dependence on LCD and void fraction is informative for describing the model, not a standalone mechanistic proof.

The principal limitation is that **high-uptake MOFs can be underestimated**, which could cause promising candidates to be missed in future screening. Model evaluation here is within a single 1,000-record hMOF subset, without independent experimental validation. Moreover, performance under other pressures, temperatures, mixtures, and materials families has not been established. Xe uptake is not the same outcome as Xe/Kr selectivity.

## 9. Conclusions and Future Work

**Conclusion:** Both tree-ensemble models achieve **approximately R² = 0.77** and **RMSE = 0.61 mmol/g** when predicting simulated Xe component uptake for 200 held-out hMOFs. Structural descriptors provide useful predictive signal, but high-uptake errors and limited data coverage remain important challenges.

**Future work:** Expand public MOF coverage; assess dataset sampling bias; tune models using train-only grouped CV; evaluate optional GPR with uncertainty calibration; include chemistry-aware descriptors; test across materials families, temperatures, and pressures; and add Kr uptake and selectivity labels before making Xe/Kr separation claims.

## 10. References and Literature Context

1. Bobbitt, N. S., et al. (2023). **MOFX-DB: An Online Database of Computational Adsorption Data for Nanoporous Materials.** *Journal of Chemical & Engineering Data*, 68(2), 483–498. https://doi.org/10.1021/acs.jced.2c00583  
   *Role:* Public data source and database documentation.
2. Sikora, B. J., et al. (2012). **Thermodynamic analysis of Xe/Kr selectivity in over 137,000 hypothetical metal–organic frameworks.** *Chemical Science*, 3, 2217–2223. https://doi.org/10.1039/C2SC01097F  
   *Role:* Original simulation methodology and Xe/Kr conditions.
3. **Control of Zeolite Local Polarity toward Efficient Xenon/Krypton Separation.** (2024). *Journal of the American Chemical Society*, 146(12), 8335–8342. https://doi.org/10.1021/jacs.3c13994  
   *Role:* Physical motivation for the importance of local chemical environment.
4. Chen, D., et al. (2025). **Size-Inverse Molecular Sieving Xenon/Krypton Separation through Cation-Tuned Gating Effect within Linde Type A Zeolites.** *Nature Communications*, 16, 9849. https://doi.org/10.1038/s41467-025-64823-y  
   *Role:* Examples of pore geometry and gating effects.
5. **Synergistic Machine Learning and Molecular Simulation for Xenon Adsorption and Separation: Mechanisms, Screening, and Performance Validation.** (2026). *Chemical Engineering Science*, 335, 124481. https://doi.org/10.1016/j.ces.2026.124481  
   *Role:* Related machine-learning-based screening literature.

## Acknowledgments

This independent course exercise uses publicly accessible literature and computational adsorption data only. It does not reproduce or disclose unpublished research-group datasets, slide figures, or internal research results.
