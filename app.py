from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# ===============================
# LOAD MODEL & SCALER
# ===============================
model = joblib.load('model_knn.pkl')
scaler = joblib.load('scaler.pkl')

# ===============================
# RENTANG NORMAL MEDIS
# ===============================
NORMAL_RANGE = {
    'Total Bilirubin': (0.3, 1.2),
    'Direct Bilirubin': (0.0, 0.3),
    'Alkaline Phosphatase': (44, 147),
    'ALT': (7, 56),
    'AST': (10, 40),
    'Total Protein': (6.0, 8.3),
    'Albumin': (3.5, 5.0),
    'A/G Ratio': (1.0, 2.5)
}

# ===============================
# ROUTE UTAMA
# ===============================
@app.route('/', methods=['GET', 'POST'])
def index():

    # ---- DEFAULT (AGAR TIDAK ERROR DI GET) ----
    prediction = None
    probability = None
    summary = None
    normal_status = {}
    chart_labels = []
    chart_values = []
    chart_colors = []

    # ---- SAAT FORM DISUBMIT ----
    if request.method == 'POST':

        # Ambil input user
        summary = {
            'Umur': float(request.form['age']),
            'Jenis Kelamin': 'Laki-laki' if request.form['gender'] == '1' else 'Perempuan',
            'Total Bilirubin': float(request.form['total_bilirubin']),
            'Direct Bilirubin': float(request.form['direct_bilirubin']),
            'Alkaline Phosphatase': float(request.form['alkaline_phosphotase']),
            'ALT': float(request.form['alt']),
            'AST': float(request.form['ast']),
            'Total Protein': float(request.form['total_proteins']),
            'Albumin': float(request.form['albumin']),
            'A/G Ratio': float(request.form['ag_ratio'])
        }

        # Cek normal / tidak normal + data grafik
        for key, value in summary.items():
            if key in NORMAL_RANGE:
                low, high = NORMAL_RANGE[key]
                status = "Normal" if low <= value <= high else "Tidak Normal"
                normal_status[key] = status

                chart_labels.append(key)
                chart_values.append(value)
                chart_colors.append(
                    'rgba(46, 204, 113, 0.8)' if status == "Normal"
                    else 'rgba(231, 76, 60, 0.8)'
                )

        # Data ke model (URUTAN HARUS SAMA SAAT TRAINING)
        data = np.array([
            summary['Umur'],
            1 if summary['Jenis Kelamin'] == 'Laki-laki' else 0,
            summary['Total Bilirubin'],
            summary['Direct Bilirubin'],
            summary['Alkaline Phosphatase'],
            summary['ALT'],
            summary['AST'],
            summary['Total Protein'],
            summary['Albumin'],
            summary['A/G Ratio']
        ]).reshape(1, -1)

        # Scaling
        data_scaled = scaler.transform(data)

        # Prediksi
        result = model.predict(data_scaled)[0]
        prob = model.predict_proba(data_scaled)

        probability = round(np.max(prob) * 100, 2)
        prediction = "🟥 Berisiko Penyakit Liver" if result == 1 else "🟩 Tidak Berisiko Penyakit Liver"

    # ---- RENDER HALAMAN ----
    return render_template(
        'index.html',
        prediction=prediction,
        probability=probability,
        summary=summary,
        normal_status=normal_status,
        chart_labels=chart_labels,
        chart_values=chart_values,
        chart_colors=chart_colors
    )


if __name__ == '__main__':
    app.run(debug=True)
