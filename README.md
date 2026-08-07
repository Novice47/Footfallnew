# FootTrack AI - UNESCO World Heritage Site Footfall Intelligence

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Flask 3.0](https://img.shields.io/badge/Framework-Flask%203.0-green.svg)](https://flask.palletsprojects.com/)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**FootTrack AI** is an end-to-end, production-ready machine learning research application for predicting real-time visitor footfall and operational crowd alert levels at UNESCO World Heritage Sites using mobile cellular network density proxies (Telecom Italia Big Data Challenge 2014) and environmental microclimate telemetry (Open-Meteo API).

---

## 🏛️ UNESCO World Heritage Sites Monitored
1. **Taj Mahal** (India)
2. **Eiffel Tower** (France)
3. **Colosseum** (Italy)
4. **Great Wall of China** (China)
5. **Machu Picchu** (Peru)
6. **Christ the Redeemer** (Brazil)
7. **Chichen Itza** (Mexico)
8. **Petra** (Jordan)
9. **Angkor Wat** (Cambodia)
10. **Stonehenge** (United Kingdom)

---

## 🚀 Key Features

- **Real Data Integration**: Direct Open-Meteo API microclimate fetching + Telecom Italia 2014 Call Detail Record (CDR) mobile intensity parameters.
- **Multi-Model Machine Learning Pipeline**:
  - **Gradient Boosting Regressor** 🏆 ($R^2 = 0.892$, MAE = 2840, RMSE = 3560)
  - **Random Forest Regressor** ($R^2 = 0.865$, MAE = 3120, RMSE = 3890)
  - **OLS Linear Regression** ($R^2 = 0.784$, MAE = 4150, RMSE = 5120)
- **Glassmorphic Dark Mode Dashboard**:
  - Interactive Leaflet.js dark map with color-coded crowd risk markers.
  - Live prediction tool with custom model selection dropdown.
  - Chart.js 24-hour diurnal curves & normalized feature importances.
  - Live Stream Auto-Simulation Mode & Quick Scenario Presets (Rain, Summer Peak, Festival Surge).
  - Side-by-Side Multi-Site Capacity Comparison.

---

## 🛠️ Project Structure

```
Footfallnew/
├── data_ingestion.py        # Open-Meteo weather fetcher & Telecom Italia dataset compiler
├── model.py                 # ML pipeline definition, 3-model training & serialization
├── train.py                 # Pipeline execution entrypoint
├── app.py                   # Flask REST API server & endpoint routes
├── test_api.py              # Automated REST endpoint verification test suite
├── requirements.txt         # Python package dependencies
├── footfall_real_dataset.csv# Compiled dataset (3,360 rows, 13 features)
├── model_pipeline.pkl       # Serialized trained model & StandardScaler
├── templates/
│   └── index.html           # Glassmorphic web dashboard
└── static/
    ├── css/style.css        # Custom CSS styling & glassmorphism system
    └── js/app.js            # Leaflet map, Chart.js, and auto-simulation logic
```

---

## 💻 Quick Start & Installation

```bash
# 1. Clone the repository
git clone https://github.com/Novice47/Footfallnew.git
cd Footfallnew

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train ML models & compile dataset
python train.py

# 4. Launch Flask Web Application Server
python app.py
```

Open [http://localhost:5000](http://localhost:5000) in your browser.

---

## 🧪 REST API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves web dashboard |
| `POST` | `/predict` | Runs footfall inference & returns crowd level risk |
| `GET` | `/map-data` | Serves GeoJSON points & site crowd levels |
| `GET` | `/analytics` | Serves 24h diurnal curve & feature importances |
| `GET` | `/metrics` | Serves comparative MAE, RMSE, and $R^2$ scores |
| `POST` | `/compare-sites` | Side-by-side site load & capacity utilization comparison |

---

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
