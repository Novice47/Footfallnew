/**
 * FootTrack AI - Interactive Dashboard Logic
 * Leaflet.js Map, Live Prediction Form, Open-Meteo Integration, Chart.js Analytics
 */

document.addEventListener('DOMContentLoaded', () => {
    initMap();
    initPredictionForm();
    loadAnalytics();
    loadMetrics();
});

let map;
let markersGroup;
let hourlyChart;
let featureChart;
let sitesData = [];
let loadedMetrics = {};
let bestModelName = 'XGBoost Regressor';

// 1. Initialize Leaflet Dark Map (Open-source CARTO Dark Matter tiles, no API key required)
function initMap() {
    map = L.map('map-container', {
        center: [20.0, 10.0],
        zoom: 2,
        zoomControl: true,
        attributionControl: true
    });

    const cartoDarkLayer = L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png', {
        attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors &copy; <a href="https://carto.com/attributions">CARTO</a>',
        maxZoom: 19,
        subdomains: 'abcd'
    });

    let fallbackApplied = false;
    cartoDarkLayer.on('tileerror', () => {
        if (fallbackApplied) return;
        fallbackApplied = true;
        L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
            attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
            maxZoom: 19
        }).addTo(map);
    });

    cartoDarkLayer.addTo(map);

    markersGroup = L.layerGroup().addTo(map);

    fetch('/map-data')
        .then(res => res.json())
        .then(data => {
            sitesData = data.sites || [];
            populateSiteDropdown(sitesData);
            renderMapMarkers(data.features);
        })
        .catch(err => console.error('Error fetching map data:', err));
}

function zoomToAll() {
    if (markersGroup && markersGroup.getLayers().length > 0) {
        const bounds = L.featureGroup(markersGroup.getLayers()).getBounds();
        map.fitBounds(bounds, { padding: [40, 40] });
    } else {
        map.setView([20.0, 10.0], 2);
    }
}

function renderMapMarkers(features) {
    markersGroup.clearLayers();

    features.forEach(feature => {
        const coords = feature.geometry.coordinates; // [lon, lat]
        const props = feature.properties;

        const pulseIcon = L.divIcon({
            className: 'custom-pulse-marker',
            html: `<div class="marker-inner" style="background-color: ${props.marker_color}; color: ${props.marker_color};"></div>`,
            iconSize: [24, 24],
            iconAnchor: [12, 12]
        });

        const popupContent = `
            <div style="font-family: 'Inter', sans-serif; color: #1e293b; padding: 4px;">
                <h4 style="font-family: 'Outfit', sans-serif; margin: 0 0 6px 0; font-size: 16px; font-weight: 700;">${props.name}</h4>
                <p style="margin: 2px 0; font-size: 13px; color: #64748b;">📍 ${props.country}</p>
                <div style="margin-top: 8px; font-size: 13px;">
                    <p style="margin: 2px 0;"><strong>Base Capacity:</strong> ${props.base_capacity.toLocaleString()} / hr</p>
                    <p style="margin: 2px 0;"><strong>Avg Footfall:</strong> ${props.average_footfall.toLocaleString()} / hr</p>
                    <p style="margin: 6px 0 0 0;">
                        <span style="background-color: ${props.marker_color}; color: #ffffff; padding: 3px 8px; border-radius: 12px; font-weight: 600; font-size: 11px; text-transform: uppercase;">
                            ${props.crowd_level} Crowd
                        </span>
                    </p>
                </div>
            </div>
        `;

        const marker = L.marker([coords[1], coords[0]], { icon: pulseIcon }).addTo(markersGroup);
        marker.bindPopup(popupContent);
    });
}

function populateSiteDropdown(sites) {
    const dropdown = document.getElementById('site_select');
    if (!dropdown) return;

    dropdown.innerHTML = '';
    sites.forEach(site => {
        const option = document.createElement('option');
        option.value = site.id;
        option.textContent = `${site.name} (${site.country})`;
        dropdown.appendChild(option);
    });

    // Auto load first site weather
    if (sites.length > 0) {
        onSiteSelected(sites[0]);
    }

    dropdown.addEventListener('change', (e) => {
        const selectedId = parseInt(e.target.value);
        const site = sites.find(s => s.id === selectedId);
        if (site) {
            onSiteSelected(site);
        }
    });
}

function onSiteSelected(site) {
    document.getElementById('latitude').value = site.lat;
    document.getElementById('longitude').value = site.lon;

    // Pan map to site
    if (map) {
        map.flyTo([site.lat, site.lon], 5, { duration: 1.5 });
    }

    // Fetch real-time weather from Open-Meteo
    fetchRealtimeWeather(site.lat, site.lon);
}

function fetchRealtimeWeather(lat, lon) {
    const weatherBadge = document.getElementById('weather-status-badge');
    if (weatherBadge) weatherBadge.textContent = 'Fetching Live Open-Meteo Weather...';

    const url = `https://api.open-meteo.com/v1/forecast?latitude=${lat}&longitude=${lon}&current=temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m`;

    fetch(url)
        .then(res => res.json())
        .then(data => {
            if (data.current) {
                const c = data.current;
                document.getElementById('temperature_2m').value = c.temperature_2m ?? 24.0;
                document.getElementById('relative_humidity_2m').value = c.relative_humidity_2m ?? 60.0;
                document.getElementById('precipitation').value = c.precipitation ?? 0.0;
                document.getElementById('wind_speed_10m').value = c.wind_speed_10m ?? 12.0;

                if (weatherBadge) weatherBadge.textContent = `Live Open-Meteo Sync: ${c.temperature_2m}°C, ${c.relative_humidity_2m}% RH`;
            }
        })
        .catch(err => {
            console.warn('Could not fetch live Open-Meteo weather:', err);
            if (weatherBadge) weatherBadge.textContent = 'Using default weather parameters';
        });
}

// 2. Initialize Prediction Form & Real-Time Sync
function initPredictionForm() {
    const form = document.getElementById('prediction-form');
    if (!form) return;

    // Sync sliders with span labels
    const sliders = ['telecom_call_density', 'telecom_sms_density', 'telecom_internet_density', 'wifi_probe_count'];
    sliders.forEach(id => {
        const slider = document.getElementById(id);
        const label = document.getElementById(`${id}_val`);
        if (slider && label) {
            slider.addEventListener('input', (e) => {
                label.textContent = e.target.value;
            });
        }
    });

    const modelSelect = document.getElementById('model_select');
    if (modelSelect) {
        modelSelect.addEventListener('change', (e) => {
            updateDisplayedModelMetrics(e.target.value);
        });
    }

    form.addEventListener('submit', (e) => {
        e.preventDefault();
        runPrediction();
    });
}

function runPrediction() {
    const siteSelect = document.getElementById('site_select');
    const selectedOptionText = siteSelect.options[siteSelect.selectedIndex].text;
    const siteName = selectedOptionText.split(' (')[0];
    const modelSelect = document.getElementById('model_select');
    const modelName = modelSelect ? modelSelect.value : 'XGBoost Regressor';

    const payload = {
        site_name: siteName,
        model_name: modelName,
        latitude: parseFloat(document.getElementById('latitude').value),
        longitude: parseFloat(document.getElementById('longitude').value),
        temperature_2m: parseFloat(document.getElementById('temperature_2m').value),
        relative_humidity_2m: parseFloat(document.getElementById('relative_humidity_2m').value),
        precipitation: parseFloat(document.getElementById('precipitation').value),
        wind_speed_10m: parseFloat(document.getElementById('wind_speed_10m').value),
        is_weekend: parseInt(document.getElementById('is_weekend').value),
        hour_of_day: parseInt(document.getElementById('hour_of_day').value),
        month: parseInt(document.getElementById('month').value),
        telecom_call_density: parseFloat(document.getElementById('telecom_call_density').value),
        telecom_sms_density: parseFloat(document.getElementById('telecom_sms_density').value),
        telecom_internet_density: parseFloat(document.getElementById('telecom_internet_density').value),
        wifi_probe_count: parseFloat(document.getElementById('wifi_probe_count').value)
    };

    const btn = document.getElementById('predict-btn');
    btn.disabled = true;
    btn.innerHTML = '<span class="animate-spin inline-block mr-2">⏳</span> Computing Inference...';

    fetch('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
    })
    .then(res => res.json())
    .then(data => {
        btn.disabled = false;
        btn.innerHTML = '✨ Run Footfall Inference';

        if (data.success) {
            displayPredictionResult(data);
        } else {
            alert(`Prediction error: ${data.error}`);
        }
    })
    .catch(err => {
        btn.disabled = false;
        btn.innerHTML = '✨ Run Footfall Inference';
        console.error('Error running prediction:', err);
    });
}

function displayPredictionResult(data) {
    const resCard = document.getElementById('prediction-result-card');
    const countEl = document.getElementById('res-predicted-count');
    const crowdBadge = document.getElementById('res-crowd-badge');
    const recEl = document.getElementById('res-recommendation');
    const modelEl = document.getElementById('res-model-used');
    const siteTitle = document.getElementById('res-site-title');

    siteTitle.textContent = data.site_name;
    countEl.textContent = data.predicted_footfall.toLocaleString();
    
    crowdBadge.textContent = `${data.crowd_level} Crowd Level`;
    crowdBadge.style.backgroundColor = data.alert_color;

    recEl.textContent = data.recommendation;
    const m = data.model_metrics || loadedMetrics[data.model_used] || {};
    const metricSuffix = m.R2 !== undefined ? ` (R²: ${m.R2}, MAE: ${Number(m.MAE).toLocaleString()})` : '';
    modelEl.textContent = `Model: ${data.model_used}${metricSuffix}`;

    resCard.classList.remove('hidden');
    resCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// 3. Load Analytics Charts (Chart.js)
function loadAnalytics() {
    fetch('/analytics')
        .then(res => res.json())
        .then(data => {
            renderHourlyTrendChart(data.hourly_trend);
            renderFeatureImportanceChart(data.feature_importances);
        })
        .catch(err => console.error('Error loading analytics:', err));
}

function renderHourlyTrendChart(hourlyData) {
    const ctx = document.getElementById('hourlyTrendChart');
    if (!ctx) return;

    const labels = Array.from({ length: 24 }, (_, i) => `${i.toString().padStart(2, '0')}:00`);

    if (hourlyChart) hourlyChart.destroy();

    const gradient = ctx.getContext('2d').createLinearGradient(0, 0, 0, 300);
    gradient.addColorStop(0, 'rgba(6, 182, 212, 0.4)');
    gradient.addColorStop(1, 'rgba(6, 182, 212, 0.0)');

    hourlyChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [{
                label: 'Hourly Visitor Footfall Profile',
                data: hourlyData,
                borderColor: '#06b6d4',
                borderWidth: 3,
                fill: true,
                backgroundColor: gradient,
                tension: 0.4,
                pointRadius: 4,
                pointHoverRadius: 7,
                pointBackgroundColor: '#6366f1'
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { labels: { color: '#475569', font: { family: 'Inter' } } }
            },
            scales: {
                x: { grid: { color: 'rgba(0,0,0,0.06)' }, ticks: { color: '#475569' } },
                y: { grid: { color: 'rgba(0,0,0,0.06)' }, ticks: { color: '#475569' } }
            }
        }
    });
}

function renderFeatureImportanceChart(importances) {
    const ctx = document.getElementById('featureImportanceChart');
    if (!ctx) return;

    const keys = Object.keys(importances);
    const values = Object.values(importances);

    // Format label strings cleanly
    const formattedLabels = keys.map(k => k.replace(/_/g, ' ').toUpperCase());

    if (featureChart) featureChart.destroy();

    featureChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: formattedLabels,
            datasets: [{
                label: 'Normalized Relative Feature Weight',
                data: values,
                backgroundColor: [
                    '#4f46e5', '#0891b2', '#059669', '#d97706', '#7c3aed',
                    '#db2777', '#2563eb', '#0d9488', '#e11d48', '#9333ea',
                    '#0284c7', '#16a34a', '#ca8a04'
                ],
                borderRadius: 6
            }]
        },
        options: {
            indexAxis: 'y',
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false }
            },
            scales: {
                x: { grid: { color: 'rgba(0,0,0,0.06)' }, ticks: { color: '#475569' } },
                y: { grid: { color: 'rgba(0,0,0,0.06)' }, ticks: { color: '#475569', font: { size: 11 } } }
            }
        }
    });
}

// 4. Load Metrics & Comparative Table
function loadMetrics() {
    fetch('/metrics')
        .then(res => res.json())
        .then(data => {
            loadedMetrics = data.metrics || {};
            bestModelName = data.best_model || 'XGBoost Regressor';

            const modelSelect = document.getElementById('model_select');
            const activeModel = (modelSelect && loadedMetrics[modelSelect.value]) ? modelSelect.value : bestModelName;
            updateDisplayedModelMetrics(activeModel);
        })
        .catch(err => console.error('Error loading metrics:', err));
}

function updateDisplayedModelMetrics(modelName) {
    const scores = loadedMetrics[modelName] || loadedMetrics[bestModelName] || {};

    const bestModelEl = document.getElementById('metric-best-model');
    const r2El = document.getElementById('metric-r2');
    const maeEl = document.getElementById('metric-mae');
    const rmseEl = document.getElementById('metric-rmse');

    if (bestModelEl) bestModelEl.textContent = modelName;
    if (r2El) r2El.textContent = scores.R2 !== undefined ? scores.R2 : 'N/A';
    if (maeEl) maeEl.textContent = scores.MAE !== undefined ? Number(scores.MAE).toLocaleString() : 'N/A';
    if (rmseEl) rmseEl.textContent = scores.RMSE !== undefined ? Number(scores.RMSE).toLocaleString() : 'N/A';

    const inlineR2 = document.getElementById('inline-metric-r2');
    const inlineMae = document.getElementById('inline-metric-mae');
    const inlineRmse = document.getElementById('inline-metric-rmse');
    if (inlineR2) inlineR2.textContent = scores.R2 !== undefined ? scores.R2 : 'N/A';
    if (inlineMae) inlineMae.textContent = scores.MAE !== undefined ? Number(scores.MAE).toLocaleString() : 'N/A';
    if (inlineRmse) inlineRmse.textContent = scores.RMSE !== undefined ? Number(scores.RMSE).toLocaleString() : 'N/A';

    renderMetricsTable(loadedMetrics, modelName);
}

function renderMetricsTable(metrics, activeModel) {
    const tbody = document.getElementById('metrics-table-body');
    if (!tbody) return;

    tbody.innerHTML = '';
    for (const [modelName, scores] of Object.entries(metrics)) {
        const isSelected = modelName === activeModel;
        const isBest = modelName === bestModelName;
        const tr = document.createElement('tr');
        tr.className = `border-b border-slate-100 transition-colors ${isSelected ? 'bg-indigo-50/80' : 'hover:bg-slate-50'}`;

        const badge = isBest
            ? ' <span class="ml-1.5 px-2 py-0.5 rounded-full text-[10px] font-bold bg-emerald-100 text-emerald-700">Best</span>'
            : (isSelected ? ' <span class="ml-1.5 px-2 py-0.5 rounded-full text-[10px] font-bold bg-indigo-100 text-indigo-700">Active</span>' : '');

        tr.innerHTML = `
            <td class="py-3 px-4 text-sm font-medium ${isSelected ? 'text-indigo-700 font-bold' : 'text-slate-700'}">
                ${modelName}${badge}
            </td>
            <td class="py-3 px-4 text-sm text-slate-600 font-medium">${Number(scores.MAE).toLocaleString()}</td>
            <td class="py-3 px-4 text-sm text-slate-600 font-medium">${Number(scores.RMSE).toLocaleString()}</td>
            <td class="py-3 px-4 text-sm font-bold ${isSelected ? 'text-indigo-700' : 'text-slate-700'}">${scores.R2}</td>
        `;
        tbody.appendChild(tr);
    }
}

// 5. Interactive Map Filtering
let allMapFeatures = [];
function filterMap(level) {
    const filterPills = ['filter-all', 'filter-low', 'filter-mod', 'filter-high'];
    filterPills.forEach(id => {
        const el = document.getElementById(id);
        if (el) {
            el.className = "px-3 py-1.5 rounded-xl bg-white border border-slate-200 text-slate-600 text-[11px] font-semibold transition-all shadow-sm hover:bg-slate-50";
        }
    });

    const activeEl = document.getElementById(`filter-${level === 'all' ? 'all' : level.toLowerCase().substring(0, 3)}`);
    if (activeEl) {
        activeEl.className = "px-3 py-1.5 rounded-xl bg-indigo-50 border border-indigo-100 text-indigo-700 text-[11px] font-semibold transition-all shadow-sm";
    }

    if (!allMapFeatures || allMapFeatures.length === 0) return;

    if (level === 'all') {
        renderMapMarkers(allMapFeatures);
    } else {
        const filtered = allMapFeatures.filter(f => f.properties.crowd_level === level);
        renderMapMarkers(filtered);
    }
}

// Store map features globally when loaded
const originalRenderMapMarkers = renderMapMarkers;
renderMapMarkers = function(features) {
    if (!allMapFeatures || allMapFeatures.length === 0) {
        allMapFeatures = features;
    }
    originalRenderMapMarkers(features);
};

// 6. Quick Scenario Presets Simulator
function applyPreset(presetType) {
    if (presetType === 'rain') {
        document.getElementById('precipitation').value = 14.5;
        document.getElementById('temperature_2m').value = 16.0;
        document.getElementById('wind_speed_10m').value = 28.0;
        document.getElementById('telecom_call_density').value = 20;
        document.getElementById('telecom_call_density_val').textContent = 20;
        document.getElementById('telecom_internet_density').value = 90;
        document.getElementById('telecom_internet_density_val').textContent = 90;
        document.getElementById('wifi_probe_count').value = 40;
        document.getElementById('wifi_probe_count_val').textContent = 40;
    } else if (presetType === 'summer') {
        document.getElementById('precipitation').value = 0.0;
        document.getElementById('temperature_2m').value = 25.0;
        document.getElementById('relative_humidity_2m').value = 45.0;
        document.getElementById('hour_of_day').value = 14;
        document.getElementById('is_weekend').value = 1;
        document.getElementById('telecom_call_density').value = 75;
        document.getElementById('telecom_call_density_val').textContent = 75;
        document.getElementById('telecom_internet_density').value = 380;
        document.getElementById('telecom_internet_density_val').textContent = 380;
        document.getElementById('wifi_probe_count').value = 280;
        document.getElementById('wifi_probe_count_val').textContent = 280;
    } else if (presetType === 'festival') {
        document.getElementById('precipitation').value = 0.0;
        document.getElementById('temperature_2m').value = 24.0;
        document.getElementById('hour_of_day').value = 16;
        document.getElementById('is_weekend').value = 1;
        document.getElementById('telecom_call_density').value = 135;
        document.getElementById('telecom_call_density_val').textContent = 135;
        document.getElementById('telecom_sms_density').value = 85;
        document.getElementById('telecom_sms_density_val').textContent = 85;
        document.getElementById('telecom_internet_density').value = 520;
        document.getElementById('telecom_internet_density_val').textContent = 520;
        document.getElementById('wifi_probe_count').value = 450;
        document.getElementById('wifi_probe_count_val').textContent = 450;
    }
    runPrediction();
}

// 7. Multi-Site Side-by-Side Comparison
function runSiteComparison() {
    const grid = document.getElementById('comparison-grid');
    if (!grid) return;

    grid.innerHTML = '<div class="col-span-3 text-center py-6 text-slate-400 text-xs">Computing side-by-side site load metrics...</div>';

    fetch('/compare-sites', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ site_ids: [1, 2, 4], hour_of_day: parseInt(document.getElementById('hour_of_day').value || 14) })
    })
    .then(res => res.json())
    .then(data => {
        if (!data.success || !data.comparison) return;

        grid.innerHTML = '';
        data.comparison.forEach(item => {
            const card = document.createElement('div');
            card.className = 'p-5 rounded-2xl bg-white border border-slate-200/70 space-y-3 shadow-sm hover:shadow-md transition-shadow';
            
            card.innerHTML = `
                <div class="flex items-center justify-between">
                    <div>
                        <h4 class="font-bold text-slate-800 text-sm font-heading">${item.name}</h4>
                        <span class="text-xs text-slate-400 font-semibold">${item.country}</span>
                    </div>
                    <span class="px-2.5 py-0.5 rounded-full text-[10px] font-bold text-white shadow-sm" style="background-color: ${item.color};">
                        ${item.crowd_level}
                    </span>
                </div>

                <div class="space-y-1.5">
                    <div class="flex justify-between text-xs font-semibold">
                        <span class="text-slate-500">Predicted Load:</span>
                        <span class="font-bold text-indigo-600">${item.predicted_footfall.toLocaleString()} / hr</span>
                    </div>
                    <div class="flex justify-between text-xs font-semibold">
                        <span class="text-slate-500">Capacity Meter:</span>
                        <span class="font-bold text-slate-700">${item.utilization_percent}%</span>
                    </div>
                    <div class="w-full h-2 rounded-full bg-slate-100 overflow-hidden">
                        <div class="h-full rounded-full transition-all duration-700" style="width: ${item.utilization_percent}%; background-color: ${item.color};"></div>
                    </div>
                </div>

                <div class="text-[10px] text-slate-400 font-bold uppercase tracking-wider pt-2 border-t border-slate-100">
                    Max Capacity Limit: ${item.base_capacity.toLocaleString()} / hr
                </div>
            `;
            grid.appendChild(card);
        });
    })
    .catch(err => console.error('Error running comparison:', err));
}

// Auto load site comparison on start
document.addEventListener('DOMContentLoaded', () => {
    setTimeout(runSiteComparison, 1000);
    initSimulationToggle();
});

// 8. Auto-Simulation Mode Ticker
let simInterval = null;
function initSimulationToggle() {
    const toggle = document.getElementById('simulation-toggle');
    if (!toggle) return;

    toggle.addEventListener('change', (e) => {
        if (e.target.checked) {
            startSimulation();
        } else {
            stopSimulation();
        }
    });
}

function startSimulation() {
    if (simInterval) clearInterval(simInterval);
    
    simInterval = setInterval(() => {
        // Increment hour automatically
        const hourInput = document.getElementById('hour_of_day');
        if (hourInput) {
            let nextHour = (parseInt(hourInput.value) + 1) % 24;
            hourInput.value = nextHour;
        }

        // Random pulse mobile signal density
        const internet = document.getElementById('telecom_internet_density');
        if (internet) {
            let current = parseInt(internet.value);
            let nextVal = Math.max(30, Math.min(550, current + Math.floor(Math.random() * 40 - 20)));
            internet.value = nextVal;
            document.getElementById('telecom_internet_density_val').textContent = nextVal;
        }

        runPrediction();
        runSiteComparison();
    }, 3500);
}

function stopSimulation() {
    if (simInterval) {
        clearInterval(simInterval);
        simInterval = null;
    }
}

