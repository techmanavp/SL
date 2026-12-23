<div align="center">

<img src="assets/banner.png" alt="Predictive Insight Engine" width="100%">

<img src="https://readme-typing-svg.demolab.com?font=Poppins&weight=600&size=22&duration=3000&pause=900&color=2BB3A3&center=true&vCenter=true&width=700&lines=How+much+is+this+house+worth%3F;From+one+feature+to+ten+features;Gradient+Descent+built+from+scratch;Best+Test+R%C2%B2+%3A+0.966" alt="Typing animation">

<img src="https://img.shields.io/badge/Python-3-3776AB?style=for-the-badge&labelColor=0B1B3A&logo=python&logoColor=white">
<img src="https://img.shields.io/badge/scikit--learn-Regression-F7931E?style=for-the-badge&labelColor=0B1B3A&logo=scikitlearn&logoColor=white">
<img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&labelColor=0B1B3A&logo=jupyter&logoColor=white">
<img src="https://img.shields.io/badge/Status-Completed-2ea44f?style=for-the-badge&labelColor=0B1B3A">

**[📓 Notebook](notebooks/House_Price_Prediction.ipynb)** • **[📄 Final Report](reports/Final_Report.pdf)** • **[📚 Theory](reports/Theory_Concepts.pdf)** • **[🎥 Video](#-video-explanation)**

</div>

---

## ✨ At a Glance

<div align="center">

| 🏠 Houses | 🧩 Features | 🏆 Best Test R² | 📉 Best RMSE | 📏 Best MAE |
|:---:|:---:|:---:|:---:|:---:|
| **4,200** | **10** | **0.966** | **₹22.7 lakh** | **₹16.6 lakh** |

</div>

> **Headline result:** degree 2 polynomial regression on all 10 features explains about **96.6%** of the price variation on unseen houses. Area alone explains only about 56%.

## 📑 Table of Contents
1. [Problem Statement](#-problem-statement)
2. [Dataset](#-dataset)
3. [Workflow](#-workflow)
4. [Exploring the Data](#-exploring-the-data)
5. [Model Results](#-model-results-test-set)
6. [Underfitting vs Overfitting](#%EF%B8%8F-underfitting-vs-overfitting)
7. [Gradient Descent](#%EF%B8%8F-gradient-descent-from-scratch)
8. [Diagnostics](#-regression-diagnostics)
9. [Business Insights](#-business-insights)
10. [Project Structure](#-project-structure)
11. [Author](#-author)

---

## 📌 Problem Statement
A real estate analytics firm wants to estimate house prices from property details. This project builds several supervised regression models, compares them, and explains **why** some perform better than others.

**Questions answered**
- How far can house area alone predict the price?
- How much do extra features help?
- When does a more complex model start to overfit?
- How do the three types of gradient descent differ?

## 📊 Dataset
4,200 houses, no missing values or duplicate rows. Target: `house_price_inr` (₹8 lakh to about ₹7.6 crore).

| Feature | Meaning |
|---|---|
| `area_sqft` | House area in sq.ft |
| `bedrooms`, `bathrooms` | Number of rooms |
| `location_score` | Location rating (1 to 10) |
| `age_years` | Age of the property |
| `distance_city_km` | Distance from the city |
| `lot_size_sqft` | Plot size |
| `has_garage`, `has_pool` | Amenities (0 / 1) |
| `renovation_years_ago` | Years since renovation |

`house_id` is only an identifier, so it is not used for training.

## 🔄 Workflow
```mermaid
flowchart LR
A[📥 Load data] --> B[📊 EDA] --> C[✂️ 80/20 split] --> D[🤖 Train models] --> E[📏 Evaluate] --> F[⚖️ Bias-variance] --> G[🏆 Best model]
classDef a fill:#10233f,stroke:#5fd0c5,color:#fff
classDef b fill:#ffb347,stroke:#10233f,color:#000
class A,B,C,D,E,F a
class G b
```

## 🔍 Exploring the Data
Area has the strongest link with price (correlation 0.76). Distance from the city pulls the price down (-0.47).

<p align="center"><img src="images/02_correlation_heatmap.png" alt="Correlation heatmap" width="75%"></p>

<details>
<summary><b>See more graphs: features vs price and price distribution</b></summary>

<img src="images/01_features_vs_price.png" alt="Features vs price" width="100%">
<img src="images/03_price_distribution.png" alt="Price distribution" width="80%">
</details>

## 🏆 Model Results (test set)
| Model | MAE (₹ lakh) | RMSE (₹ lakh) | Train R² | Test R² | Adj. R² |
|---|---|---|---|---|---|
| Simple Linear | 62.95 | 81.85 | 0.572 | 0.563 | 0.562 |
| Multiple Linear | 26.05 | 35.49 | 0.925 | 0.918 | 0.917 |
| **Polynomial (degree 2)** ⭐ | **16.57** | **22.67** | **0.968** | **0.966** | **0.964** |
| Polynomial (degree 3) | 17.08 | 23.27 | 0.971 | 0.965 | 0.946 |

<p align="center"><img src="images/08_model_comparison.png" alt="Model comparison" width="90%"></p>

### Simple vs Multiple Linear Regression
<p align="center"><img src="images/06_slr_vs_mlr.png" alt="Actual vs predicted" width="90%"></p>

The closer the points are to the red line, the better the prediction.

### Regression line (area only)
<p align="center"><img src="images/04_slr_line.png" alt="Regression line" width="75%"></p>

Each extra sq.ft adds about ₹14,788 to the predicted price (intercept about -₹11.6 lakh).

## ⚖️ Underfitting vs Overfitting
| Degree | Terms | CV RMSE (₹ lakh) | Verdict |
|---|---|---|---|
| 1 | 10 | 34.14 | Misses curves and interactions |
| 2 | 65 | 22.67 | ✅ Best balance |
| 3 | 285 | 24.24 | Starts to overfit |
| 4 | 1000 | 48.29 | Clear overfitting |

<p align="center"><img src="images/09_complexity_vs_error.png" alt="Complexity vs error" width="70%"></p>

### Bias and variance (100 bootstrap samples)
<p align="center"><img src="images/11_bias_variance.png" alt="Bias and variance" width="90%"></p>

Bias drops sharply up to degree 2. After that, variance grows with no gain in accuracy.

## ⚙️ Gradient Descent (from scratch)
Tested on the multiple linear model for 100 epochs.

| Method | Rows per update | Epochs to get within 1% of exact solution | Behaviour |
|---|---|---|---|
| Batch | 3,360 | 73 | Smooth and steady |
| Stochastic | 1 | 40 | Noisy, slowest in Python |
| Mini-batch | 32 | 9 | Good balance of speed and stability |

<p align="center"><img src="images/10_gd_convergence.png" alt="Gradient descent convergence" width="90%"></p>

## 🩺 Regression Diagnostics
Assumptions were checked on the simple linear regression model.

| Check | Result | Reading |
|---|---|---|
| Linearity | Upward, roughly linear trend | ✅ Reasonable |
| Independence | Durbin-Watson 1.98 | ✅ Satisfied |
| Constant variance | Breusch-Pagan p < 0.001 | ❌ Spread widens with price |
| Normality | Jarque-Bera p < 0.001 | ⚠️ Symmetric, but heavy tails |
| Multicollinearity (all features) | Highest VIF 5.13 (bedrooms) | ⚠️ Moderate |

<p align="center"><img src="images/05_slr_assumptions.png" alt="Assumption checks" width="90%"></p>

## 💡 Business Insights
- **Location matters:** with other features fixed, the linear model adds about ₹30.7 lakh per location score point.
- **Distance costs:** each extra km from the city lowers the estimate by about ₹0.99 lakh.
- **Use as a first estimate:** the best model is off by about ₹16.6 lakh on average, roughly 7% of the average house price. It can flag over- or under-priced listings, but a valuer should confirm the price.


## 📁 Project Structure
```
├── assets/          # banner
├── data/raw/        # dataset
├── images/          # graphs
├── models/          # saved models
├── notebooks/       # main notebook
├── reports/         # PDFs
├── requirement.txt
└── README.md
```

---
<div align="center">

## 👨‍💻 Author


**Manav Patel**
📧 manavpatel.tech@gmail.com
🔗 [GitHub](https://github.com/techmanavp) 


