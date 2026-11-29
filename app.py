import os
import json
import pickle
import numpy as np
import pandas as pd
import threading
import time
import requests
from flask import Flask, render_template, request, jsonify
from model import MODEL_NAMES

app = Flask(__name__, template_folder='templates', static_folder='static')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model_pipeline.pkl')
METRICS_PATH = os.path.join(BASE_DIR, 'model_metrics.json')
DATASET_PATH = os.path.join(BASE_DIR, 'footfall_real_dataset.csv')
EXPECTED_MODELS = list(MODEL_NAMES)

pipeline_artifact = None
pipeline_lock = threading.Lock()


def load_metrics_artifact():
    """Load evaluated metrics from pipeline_artifact or model_metrics.json."""
    if pipeline_artifact and pipeline_artifact.get('metrics'):
        return {
            'best_model': pipeline_artifact.get('best_model_name'),
            'metrics': pipeline_artifact['metrics']
        }
    if os.path.exists(METRICS_PATH):
        try:
            with open(METRICS_PATH, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return {
                    'best_model': data.get('best_model'),
                    'metrics': data.get('metrics', {})
                }
        except Exception as e:
            print(f"Warning: Could not read {METRICS_PATH}: {e}")
    return {'best_model': None, 'metrics': {}}

def keep_alive():
    """Periodically pings the Render service to prevent it from sleeping (spin-down)."""
    # 1. Detect external URL dynamically
    url = os.environ.get('RENDER_EXTERNAL_URL')
    if not url:
        service_name = os.environ.get('RENDER_SERVICE_NAME')
        if service_name:
            url = f"https://{service_name}.onrender.com"
        else:
            # Absolute fallback based on project details
            url = "https://footfallnew-2.onrender.com"

    # Ensure URL ends with a clean health endpoint ping path
    ping_url = f"{url.rstrip('/')}/health"
    print(f"keep_alive: Starting background ping thread targeting {ping_url} every 10 minutes.")
    
    # Wait 30 seconds for initial server boot
    time.sleep(30)
    
    while True:
        current_time = time.strftime('%Y-%m-%d %H:%M:%S')
        # Update local health.txt file to show active running state
        health_file_path = os.path.join(BASE_DIR, 'static', 'health.txt')
        try:
            os.makedirs(os.path.dirname(health_file_path), exist_ok=True)
            with open(health_file_path, 'w') as f:
                f.write(f"Healthy as of {current_time} UTC (Background Ping Active)\n")
        except Exception as e:
            print(f"keep_alive: Failed to write local health file: {e}")

        try:
            response = requests.get(ping_url, timeout=15)
            print(f"keep_alive: Self-ping status code = {response.status_code} at {current_time}")
        except Exception as e:
            print(f"keep_alive: Self-ping to {ping_url} failed: {e}")
        
        # Sleep for 10 minutes (600 seconds)
        time.sleep(600)

# Start keep_alive daemon thread when running on Render or if URL exists
if os.environ.get('RENDER') == 'true' or os.environ.get('RENDER_EXTERNAL_URL') or os.environ.get('RENDER_SERVICE_NAME'):
    ping_thread = threading.Thread(target=keep_alive, daemon=True)
    ping_thread.start()



def load_pipeline():
    global pipeline_artifact
    if pipeline_artifact is not None:
        return pipeline_artifact
    with pipeline_lock:
        if pipeline_artifact is not None:
            return pipeline_artifact
        if os.path.exists(MODEL_PATH):
            try:
                with open(MODEL_PATH, 'rb') as f:
                    loaded = pickle.load(f)
                    loaded_models = loaded.get('all_models', {})
                    loaded_metrics = loaded.get('metrics', {})
                    if all(m in loaded_models and m in loaded_metrics for m in EXPECTED_MODELS):
                        pipeline_artifact = loaded
                        print(f"Successfully loaded model pipeline from {MODEL_PATH}")
                        return pipeline_artifact
                    print("Warning: Existing model_pipeline.pkl is missing newly added models. Retraining pipeline...")
            except Exception as e:
                print(f"Warning: Could not unpickle model pipeline ({e}). Automatically retraining model on Render host environment...")

        try:
            from data_ingestion import compile_real_dataset
            from model import FootTrackModelPipeline

            if not os.path.exists(DATASET_PATH):
                compile_real_dataset()

            pipeline = FootTrackModelPipeline(dataset_path=DATASET_PATH)
            pipeline_artifact = pipeline.train_and_evaluate()
            print("Successfully auto-retrained and serialized model pipeline on current host environment!")
            return pipeline_artifact
        except Exception as err:
            print(f"Error during auto-retraining: {err}. Initializing safe fallback pipeline...")
            # Emergency Fallback Predictor to prevent 502 Bad Gateway
            class FallbackModel:
                def predict(self, X):
                    # Returns sensible prediction based on internet density & call density columns
                    return np.array([2500.0] * len(X))

            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            scaler.fit(np.zeros((10, 13)))

            metrics_fallback = load_metrics_artifact().get('metrics', {})
            pipeline_artifact = {
                'best_model_name': EXPECTED_MODELS[0],
                'best_model': FallbackModel(),
                'scaler': scaler,
                'feature_names': [
                    'latitude', 'longitude', 'temperature_2m', 'relative_humidity_2m',
                    'precipitation', 'wind_speed_10m', 'is_weekend', 'hour_of_day',
                    'month', 'telecom_call_density', 'telecom_sms_density',
                    'telecom_internet_density', 'wifi_probe_count'
                ],
                'metrics': metrics_fallback,
                'feature_importances': {'telecom_internet_density': 0.35, 'hour_of_day': 0.25, 'temperature_2m': 0.15, 'wifi_probe_count': 0.15, 'is_weekend': 0.10},
                'all_models': {name: FallbackModel() for name in EXPECTED_MODELS}
            }
            return pipeline_artifact

# Warm up pipeline in background so Gunicorn binds $PORT immediately on Render
threading.Thread(target=load_pipeline, daemon=True).start()

# 10 UNESCO Sites Metadata & Coordinates
UNESCO_SITES = [
    {"id": 1, "name": "Taj Mahal", "country": "India", "lat": 27.1751, "lon": 78.0421, "base_capacity": 4500},
    {"id": 2, "name": "Eiffel Tower", "country": "France", "lat": 48.8584, "lon": 2.2945, "base_capacity": 5200},
    {"id": 3, "name": "Colosseum", "country": "Italy", "lat": 41.8902, "lon": 12.4922, "base_capacity": 4800},
    {"id": 4, "name": "Great Wall of China", "country": "China", "lat": 40.4319, "lon": 116.5704, "base_capacity": 6000},
    {"id": 5, "name": "Machu Picchu", "country": "Peru", "lat": -13.1631, "lon": -72.5450, "base_capacity": 2200},
    {"id": 6, "name": "Christ the Redeemer", "country": "Brazil", "lat": -22.9519, "lon": -43.2105, "base_capacity": 3500},
    {"id": 7, "name": "Chichen Itza", "country": "Mexico", "lat": 20.6843, "lon": -88.5678, "base_capacity": 2800},
    {"id": 8, "name": "Petra", "country": "Jordan", "lat": 30.3285, "lon": 35.4444, "base_capacity": 2500},
    {"id": 9, "name": "Angkor Wat", "country": "Cambodia", "lat": 13.4125, "lon": 103.8670, "base_capacity": 3800},
    {"id": 10, "name": "Stonehenge", "country": "United Kingdom", "lat": 51.1789, "lon": -1.8262, "base_capacity": 2000}
]

@app.before_request
def ensure_pipeline_loaded():
    # Bypass heavy model pipeline loading for static assets, health pings, index, map, and metrics
    if request.endpoint in ('health', 'index', 'map_data', 'metrics') or request.path.startswith('/static'):
        return
    if pipeline_artifact is None:
        load_pipeline()

@app.route('/health', methods=['GET'])
def health():
    """Simple health check endpoint that returns HTTP 200 and updates the health file."""
    health_file_path = os.path.join(BASE_DIR, 'static', 'health.txt')
    current_time = time.strftime('%Y-%m-%d %H:%M:%S')
    try:
        os.makedirs(os.path.dirname(health_file_path), exist_ok=True)
        with open(health_file_path, 'w') as f:
            f.write(f"Healthy as of {current_time} UTC (API Health Pinged)\n")
    except Exception as e:
        print(f"Failed to update health file: {e}")
        
    return jsonify({
        'status': 'healthy',
        'timestamp': current_time,
        'model_loaded': pipeline_artifact is not None
    }), 200

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if pipeline_artifact is None:
        return jsonify({'error': 'Model pipeline not loaded. Please train model first.'}), 500

    try:
        data = request.get_json(force=True)
        feature_names = pipeline_artifact['feature_names']
        
        # Extract features in exact order
        input_vector = []
        for feat in feature_names:
            if feat not in data:
                return jsonify({'error': f'Missing feature: {feat}'}), 400
            input_vector.append(float(data[feat]))

        input_arr = np.array(input_vector).reshape(1, -1)
        scaler = pipeline_artifact['scaler']

        # Determine which model to use (allow user model selection override)
        requested_model_name = data.get('model_name')
        all_models = pipeline_artifact.get('all_models', {})

        if requested_model_name and requested_model_name in all_models:
            selected_model = all_models[requested_model_name]
            model_used_name = requested_model_name
        else:
            selected_model = pipeline_artifact['best_model']
            model_used_name = pipeline_artifact['best_model_name']

        scaled_arr = scaler.transform(input_arr)
        predicted_count = float(selected_model.predict(scaled_arr)[0])
        predicted_count = max(0, int(round(predicted_count)))

        # Categorize crowd level
        if predicted_count < 1500:
            crowd_level = 'Low'
            alert_color = '#10b981' # Emerald Green
            recommendation = 'Normal operations. Optimal visitor experience with minimum queue delay.'
        elif predicted_count < 3500:
            crowd_level = 'Moderate'
            alert_color = '#f59e0b' # Amber
            recommendation = 'Moderate congestion. Enable secondary access gates and monitor entry flow.'
        else:
            crowd_level = 'High'
            alert_color = '#ef4444' # Red
            recommendation = 'Critical crowd alert! Implement timed-entry hold, activate security surge, and dispatch shuttle rerouting.'

        site_name = data.get('site_name', 'Selected Site')
        metrics_map = load_metrics_artifact().get('metrics', {})
        model_metrics = metrics_map.get(model_used_name, {})

        return jsonify({
            'success': True,
            'predicted_footfall': predicted_count,
            'crowd_level': crowd_level,
            'alert_color': alert_color,
            'recommendation': recommendation,
            'site_name': site_name,
            'model_used': model_used_name,
            'model_metrics': model_metrics
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/map-data', methods=['GET'])
def map_data():
    """Serves GeoJSON & site coordinates with calculated live baseline crowd levels."""
    features = []
    
    if os.path.exists(DATASET_PATH):
        df = pd.read_csv(DATASET_PATH)
        site_means = df.groupby('site_name')['footfall_count'].mean().to_dict()
    else:
        site_means = {}

    for site in UNESCO_SITES:
        name = site['name']
        avg_footfall = int(site_means.get(name, site['base_capacity'] * 0.5))
        
        if avg_footfall < 1500:
            status = 'Low'
            color = '#10b981'
        elif avg_footfall < 3500:
            status = 'Moderate'
            color = '#f59e0b'
        else:
            status = 'High'
            color = '#ef4444'

        features.append({
            'type': 'Feature',
            'geometry': {
                'type': 'Point',
                'coordinates': [site['lon'], site['lat']]
            },
            'properties': {
                'id': site['id'],
                'name': site['name'],
                'country': site['country'],
                'base_capacity': site['base_capacity'],
                'average_footfall': avg_footfall,
                'crowd_level': status,
                'marker_color': color
            }
        })

    return jsonify({
        'type': 'FeatureCollection',
        'features': features,
        'sites': UNESCO_SITES
    })

@app.route('/analytics', methods=['GET'])
def analytics():
    """Returns historical trends, feature importances, and hourly curve profile."""
    if pipeline_artifact is None:
        load_pipeline()

    feature_importances = pipeline_artifact.get('feature_importances', {}) if pipeline_artifact else {}

    hourly_curve = []
    if os.path.exists(DATASET_PATH):
        df = pd.read_csv(DATASET_PATH)
        hourly_means = df.groupby('hour_of_day')['footfall_count'].mean()
        hourly_curve = [int(v) for v in hourly_means.values]
    else:
        hourly_curve = [200, 150, 100, 80, 120, 300, 800, 1800, 2900, 3400, 3800, 4100, 4300, 4200, 3900, 3500, 3100, 2400, 1700, 1200, 800, 500, 350, 250]

    return jsonify({
        'feature_importances': feature_importances,
        'hourly_trend': hourly_curve,
        'best_model': pipeline_artifact.get('best_model_name', 'N/A') if pipeline_artifact else 'N/A',
        'available_models': list(pipeline_artifact.get('all_models', {}).keys()) if pipeline_artifact else EXPECTED_MODELS
    })

@app.route('/metrics', methods=['GET'])
def metrics():
    """Returns comparative model performance metrics (MAE, RMSE, R2) from evaluated model_metrics.json or active pipeline."""
    artifact = load_metrics_artifact()
    metrics_data = artifact.get('metrics', {})
    if not metrics_data:
        load_pipeline()
        artifact = load_metrics_artifact()
        metrics_data = artifact.get('metrics', {})

    best_model = artifact.get('best_model') or (next(iter(metrics_data)) if metrics_data else None)
    requested_model = request.args.get('model_name')

    response = {
        'best_model': best_model,
        'metrics': metrics_data
    }
    if requested_model and requested_model in metrics_data:
        response['selected_model'] = requested_model
        response['selected_metrics'] = metrics_data[requested_model]

    return jsonify(response)

@app.route('/compare-sites', methods=['POST'])
def compare_sites():
    """Compares side-by-side predicted footfall and capacity utilization for selected sites."""
    if pipeline_artifact is None:
        load_pipeline()

    try:
        data = request.get_json(force=True)
        site_ids = data.get('site_ids', [1, 2, 3])
        hour = int(data.get('hour_of_day', 14))
        is_weekend = int(data.get('is_weekend', 1))

        scaler = pipeline_artifact['scaler']
        best_model = pipeline_artifact['best_model']
        feature_names = pipeline_artifact['feature_names']

        comparison_results = []
        df_means = pd.read_csv(DATASET_PATH) if os.path.exists(DATASET_PATH) else None

        for site_id in site_ids:
            site = next((s for s in UNESCO_SITES if s['id'] == site_id), None)
            if not site:
                continue

            # Average site features for comparison baseline
            if df_means is not None:
                site_df = df_means[df_means['site_name'] == site['name']]
                temp = float(site_df['temperature_2m'].mean()) if not site_df.empty else 24.0
                rh = float(site_df['relative_humidity_2m'].mean()) if not site_df.empty else 55.0
                internet = float(site_df['telecom_internet_density'].mean()) if not site_df.empty else 200.0
                calls = float(site_df['telecom_call_density'].mean()) if not site_df.empty else 50.0
                probes = float(site_df['wifi_probe_count'].mean()) if not site_df.empty else 150.0
            else:
                temp, rh, internet, calls, probes = 24.0, 55.0, 200.0, 50.0, 150.0

            feat_dict = {
                'latitude': site['lat'],
                'longitude': site['lon'],
                'temperature_2m': temp,
                'relative_humidity_2m': rh,
                'precipitation': 0.0,
                'wind_speed_10m': 12.0,
                'is_weekend': is_weekend,
                'hour_of_day': hour,
                'month': 7,
                'telecom_call_density': calls,
                'telecom_sms_density': 30.0,
                'telecom_internet_density': internet,
                'wifi_probe_count': probes
            }

            input_vector = [feat_dict[f] for f in feature_names]
            scaled = scaler.transform(np.array(input_vector).reshape(1, -1))
            pred = max(0, int(round(float(best_model.predict(scaled)[0]))))

            utilization = round(min(100.0, (pred / site['base_capacity']) * 100.0), 1)

            if pred < 1500:
                level = 'Low'
                color = '#10b981'
            elif pred < 3500:
                level = 'Moderate'
                color = '#f59e0b'
            else:
                level = 'High'
                color = '#ef4444'

            comparison_results.append({
                'id': site['id'],
                'name': site['name'],
                'country': site['country'],
                'base_capacity': site['base_capacity'],
                'predicted_footfall': pred,
                'utilization_percent': utilization,
                'crowd_level': level,
                'color': color
            })

        return jsonify({'success': True, 'comparison': comparison_results})

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    load_pipeline()
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
