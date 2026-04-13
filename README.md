<div align="center">
  <h1>⚡ AI-Powered Energy Consumption Forecasting System</h1>
  <p>
    An end-to-end Machine Learning pipeline predicting short-term electricity consumption with high precision.
    <br><i>Developed by <b>Navale Harshal</b></i>
  </p>
  
  [![Python version](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
  [![Scikit-Learn](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange.svg)](https://scikit-learn.org/)
  [![Pandas](https://img.shields.io/badge/Data%20Processing-Pandas-green.svg)](https://pandas.pydata.org/)
  [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

</div>

<br />

## 📖 Table of Contents
- [About the Project](#-about-the-project)
- [Business Impact](#-business-impact)
- [Technical Architecture](#-technical-architecture)
- [Evaluation Metrics](#-evaluation-metrics)
- [Visual Insights](#-visual-insights)
- [Repository Structure](#-repository-structure)
- [Getting Started](#-getting-started)
- [Connect with the Author](#-connect-with-the-author)

---

## 📌 About the Project

This project implements an industry-standard Machine Learning forecasting pipeline to predict commercial power demand (in Megawatts). 

Because real corporate energy data is strictly private, this repository utilizes an intelligently **simulated 1-year time-series dataset** (8,760 hours). The virtual simulation mathematically models real-world energy drivers:
- **Base load requirements** (e.g., servers and mandatory infrastructure)
- **Business hour scaling** (e.g., 8 AM - 6 PM traffic peaks)
- **Weekend drop-offs** (e.g., factories shutting down on Sundays)
- **HVAC temperature anomalies** (e.g., AC units activating during hot afternoons)

---

## 🏢 Business Impact

Accurate short-term load forecasting solves critical scaling problems across multiple sectors:
- **Smart Cities & Power Grids:** Preventing load-shedding and blackouts by routing grid supply proactively during peak afternoon hours.
- **Data Centers:** Anticipating massive predictive cooling operations hours before server loads heat the facilities.
- **Manufacturing & Heavy Industry:** Shifting energy-intensive manufacturing runs to off-peak hours based on precise cost-per-MW predictions.

---

## ⚙️ Technical Architecture

### 1. Data Engineering & Feature Extraction
- **Temporal Parsing:** Extraction of `hour`, `day_of_week`, and `is_weekend` to teach seasonal human behaviors to the algorithm.
- **Lag Features (`lag_24h`):** Time-shifting energy vectors so the model gains "memory" of usage behavior exactly 24 hours prior.

### 2. Modeling
- Algorithm: **Random Forest Regressor** (`sklearn.ensemble`)
- **Why?** Random Forest algorithms provide exceptional non-linear mapping for tabular time-series data while remaining highly interpretable via feature importance mappings, bypassing the black-box nature of Deep Learning LSTMs.

---

## 📊 Evaluation Metrics

The forecaster was tested on chronological hold-out data mimicking a live business deployment. 

| Metric | Score | Explanation |
|---|---|---|
| **R² Score** | `0.93` | Explains 93% of the natural variance in power consumption. |
| **MAPE** | `4.99%` | Model predictions are ~95% perfectly accurate (Industry gold standard). |
| **RMSE** | `3.81 MW` | Total absolute dispersion mapping. |
| **MAE** | `2.82 MW` | The system misses actual demand by only 2.82 Megawatts on average. |

---

## 📈 Visual Insights

### 1. Actual vs Predicted Power Demand
*Tracking predictive power across a 1-week deployment period.*
<br>
![Actual vs Predicted](images/actual_vs_predicted.png)

### 2. Hourly Energy Load Curve
*Modeling the high variance between off-peak nights and peak business hours.*
<br>
![Hourly Distribution](images/hourly_distribution.png)

### 3. Predictive Feature Matrix
*Mathematical proof that `temperature` and `hour of day` heavily dictate human energy usage.*
<br>
![Feature Importance](images/feature_importance.png)

---

## 📂 Repository Structure

```bash
AI-Energy-Forecasting/
├── data/
│   └── energy_data.csv            # Simulated 8,760hr time-series DB
├── images/
│   ├── actual_vs_predicted.png    # Validation plots
│   ├── feature_importance.png     # ML interpretability plots
│   └── hourly_distribution.png    # Boxplot distribution
├── models/
│   └── random_forest.pkl          # Serialized production ML model
├── outputs/
│   └── predictions_output.csv     # Tabular test results
├── src/
│   ├── data_gen.py                # Virtual corporate dataset engine
│   ├── preprocess.py              # Feature extraction & lag shifting
│   ├── model.py                   # RandomForest model training 
│   ├── evaluate.py                # Statistical scoring metrics
│   └── visualize.py               # Seaborn/Matplotlib generators
├── README.md                      # Project documentation
├── requirements.txt               # pip dependencies
└── main.py                        # Root execution pipeline
```

---

## 🚀 Getting Started

### Prerequisites
Requires Python 3.9+ to be installed locally.

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/HarshalNavale45/AI-Energy-Forecasting-Sys.git
   cd AI-Energy-Forecasting-Sys
   ```

2. **Set up Virtual Environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # Windows users: venv\Scripts\activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

### Execution
Trigger the full end-to-end pipeline (Data Generation -> Training -> Visualizations) via:
```bash
python main.py
```

All trained models, CSV datasets, logs, and generated graphical assets will populate into their respective folders.

---

## 👨‍💻 Connect with the Author

**Navale Harshal**
- **LinkedIn:** [harshal-navale](https://www.linkedin.com/in/harshal-navale-a3882a383)
- **GitHub:** [@HarshalNavale45](https://github.com/HarshalNavale45)

*If you found this project helpful for your learning, feel free to drop a ⭐ on the repository!*
