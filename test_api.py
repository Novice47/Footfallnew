import json
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app import app, load_pipeline

def test_all_endpoints():
    print("==================================================")
    print("      FootTrack AI REST API Verification          ")
    print("==================================================")

    load_pipeline()
    client = app.test_client()

    # 1. GET /
    res = client.get('/')
    assert res.status_code == 200, f"GET / failed: {res.status_code}"
    print("[OK] GET / : 200 OK (Dashboard HTML served)")

    # 2. GET /map-data
    res = client.get('/map-data')
    assert res.status_code == 200
    map_json = res.get_json()
    assert len(map_json['features']) == 10, "Should serve 10 UNESCO sites"
    print(f"[OK] GET /map-data : 200 OK (Served {len(map_json['features'])} UNESCO site GeoJSON features)")

    # 3. GET /analytics
    res = client.get('/analytics')
    assert res.status_code == 200
    analytics_json = res.get_json()
    assert len(analytics_json['hourly_trend']) == 24
    print(f"[OK] GET /analytics : 200 OK (Hourly trend 24h curve & feature importances retrieved)")

    # 4. GET /metrics
    res = client.get('/metrics')
    assert res.status_code == 200
    metrics_json = res.get_json()
    expected_models = [
        'XGBoost Regressor',
        'LSTM / Deep Neural Network',
        'CatBoost Regressor',
        'Gradient Boosting Regressor',
        'Random Forest Regressor',
        'OLS Linear Regression',
    ]
    for model_name in expected_models:
        assert model_name in metrics_json['metrics'], f"Missing metrics for {model_name}"
    print(f"[OK] GET /metrics : 200 OK (All {len(expected_models)} models' benchmark scores verified)")

    # 5. POST /predict (Test with all 6 model options)
    for model_choice in expected_models:
        sample_payload = {
            'site_name': 'Taj Mahal',
            'model_name': model_choice,
            'latitude': 27.1751,
            'longitude': 78.0421,
            'temperature_2m': 26.5,
            'relative_humidity_2m': 50.0,
            'precipitation': 0.0,
            'wind_speed_10m': 10.0,
            'is_weekend': 1,
            'hour_of_day': 14,
            'month': 7,
            'telecom_call_density': 60.0,
            'telecom_sms_density': 40.0,
            'telecom_internet_density': 320.0,
            'wifi_probe_count': 210.0
        }
        res = client.post('/predict', data=json.dumps(sample_payload), content_type='application/json')
        assert res.status_code == 200
        pred_json = res.get_json()
        assert pred_json['success'] is True
        print(f"[OK] POST /predict ({model_choice}) : Footfall = {pred_json['predicted_footfall']} visitors/hr | Model Used = '{pred_json['model_used']}'")

    # 6. POST /compare-sites
    res = client.post('/compare-sites', data=json.dumps({'site_ids': [1, 2, 3], 'hour_of_day': 14}), content_type='application/json')
    assert res.status_code == 200
    comp_json = res.get_json()
    assert comp_json['success'] is True
    print(f"[OK] POST /compare-sites : 200 OK (Compared {len(comp_json['comparison'])} heritage sites side-by-side)")

    print("\n[ALL REST API ENDPOINTS PASSED VERIFICATION PERFECTLY!]")

if __name__ == '__main__':
    test_all_endpoints()
