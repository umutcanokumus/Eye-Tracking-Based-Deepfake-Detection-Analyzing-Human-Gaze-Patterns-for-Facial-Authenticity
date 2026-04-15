"""
Eye-Tracking Deepfake Detection Experiment
==========================================
Run: python experiment/run_experiment.py
Open: https://localhost:5000

HTTPS is required so browsers grant webcam access to WebGazer.js.
A self-signed certificate is auto-generated in experiment/ssl/ on first run.
"""

import os
import csv
import random
from datetime import datetime, timezone, timedelta
from flask import Flask, render_template, request, jsonify, send_from_directory


# ── SSL certificate generation ────────────────────────────────────────────────
EXPERIMENT_DIR = os.path.dirname(os.path.abspath(__file__))
SSL_DIR  = os.path.join(EXPERIMENT_DIR, "ssl")
CERT_PEM = os.path.join(SSL_DIR, "cert.pem")
KEY_PEM  = os.path.join(SSL_DIR, "key.pem")


def ensure_ssl_cert():
    """Generate a self-signed cert/key pair if they don't already exist."""
    if os.path.isfile(CERT_PEM) and os.path.isfile(KEY_PEM):
        return

    try:
        from cryptography import x509
        from cryptography.x509.oid import NameOID
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        import ipaddress
    except ImportError:
        raise SystemExit(
            "\n[ERROR] The 'cryptography' package is required to generate SSL certs.\n"
            "Install it with:  pip install cryptography\n"
        )

    os.makedirs(SSL_DIR, exist_ok=True)

    # Generate RSA private key
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    # Build certificate
    subject = issuer = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME,         "localhost"),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME,   "TED University CMPE490"),
        x509.NameAttribute(NameOID.COUNTRY_NAME,        "TR"),
    ])
    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now)
        .not_valid_after(now + timedelta(days=825))   # ~2 years, browser limit
        .add_extension(
            x509.SubjectAlternativeName([
                x509.DNSName("localhost"),
                x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
            ]),
            critical=False,
        )
        .add_extension(
            x509.BasicConstraints(ca=True, path_length=None),
            critical=True,
        )
        .sign(key, hashes.SHA256())
    )

    # Write key
    with open(KEY_PEM, "wb") as f:
        f.write(key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        ))

    # Write cert
    with open(CERT_PEM, "wb") as f:
        f.write(cert.public_bytes(serialization.Encoding.PEM))

    print(f"[SSL] Self-signed certificate generated: {SSL_DIR}")

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(EXPERIMENT_DIR)
STIMULI_DIR  = os.path.join(BASE_DIR, "data", "stimuli")
RAW_DIR      = os.path.join(BASE_DIR, "data", "raw")

LABEL_DIRS = {
    "real":          os.path.join(STIMULI_DIR, "real"),
    "fake":          os.path.join(STIMULI_DIR, "gan_fake"),
    "diffusion_fake": os.path.join(STIMULI_DIR, "diffusion_fake"),
}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

os.makedirs(RAW_DIR, exist_ok=True)

# ── App ───────────────────────────────────────────────────────────────────────
app = Flask(__name__,
            template_folder="templates",
            static_folder="static")
app.secret_key = "eye_tracking_deepfake_2026"


# ── Helper ────────────────────────────────────────────────────────────────────
def append_csv(filepath, fieldnames, rows):
    """Append rows to a CSV file, writing header only when file is new."""
    file_exists = os.path.isfile(filepath)
    with open(filepath, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


# ── Page routes ───────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/calibration")
def calibration():
    return render_template("calibration.html")


@app.route("/instructions")
def instructions():
    return render_template("instructions.html")


@app.route("/experiment")
def experiment():
    return render_template("experiment.html")


@app.route("/thankyou")
def thankyou():
    return render_template("thankyou.html")


# ── Static stimuli ────────────────────────────────────────────────────────────
@app.route("/stimuli/<path:filename>")
def serve_stimuli(filename):
    return send_from_directory(STIMULI_DIR, filename)


# ── API: image list ────────────────────────────────────────────────────────────
@app.route("/api/images")
def api_images():
    images = []
    for label, folder in LABEL_DIRS.items():
        if not os.path.isdir(folder):
            continue
        for fname in os.listdir(folder):
            if os.path.splitext(fname)[1].lower() in IMAGE_EXTS:
                # Normalise label: diffusion_fake → fake for the CSV label column
                csv_label = "real" if label == "real" else "fake"
                images.append({
                    "image_id": f"{label}__{os.path.splitext(fname)[0]}",
                    "src":      f"/stimuli/{label}/{fname}",
                    "label":    csv_label,
                    "category": label,        # finer-grained column
                })
    random.shuffle(images)
    return jsonify(images)


# ── API: save gaze ─────────────────────────────────────────────────────────────
@app.route("/api/save_gaze", methods=["POST"])
def api_save_gaze():
    payload = request.get_json(force=True)
    participant_id = payload.get("participant_id", "unknown")
    rows = payload.get("gaze_data", [])
    if not rows:
        return jsonify({"status": "ok", "saved": 0})

    fieldnames = ["timestamp", "x", "y", "participant_id",
                  "image_id", "label", "category"]
    out_rows = []
    for r in rows:
        out_rows.append({
            "timestamp":      r.get("timestamp", ""),
            "x":              round(float(r["x"]), 2) if r.get("x") is not None else "",
            "y":              round(float(r["y"]), 2) if r.get("y") is not None else "",
            "participant_id": participant_id,
            "image_id":       r.get("image_id", ""),
            "label":          r.get("label", ""),
            "category":       r.get("category", ""),
        })

    filepath = os.path.join(RAW_DIR, "gaze.csv")
    append_csv(filepath, fieldnames, out_rows)
    return jsonify({"status": "ok", "saved": len(out_rows)})


# ── API: save calibration ─────────────────────────────────────────────────────
@app.route("/api/save_calibration", methods=["POST"])
def api_save_calibration():
    payload = request.get_json(force=True)
    participant_id = payload.get("participant_id", "unknown")
    rows = payload.get("calibration_data", [])

    fieldnames = ["participant_id", "timestamp", "point_id",
                  "target_x", "target_y",
                  "gaze_x",   "gaze_y",
                  "error_px"]
    out_rows = []
    for r in rows:
        err = ""
        if r.get("gaze_x") is not None and r.get("gaze_y") is not None:
            dx = float(r["gaze_x"]) - float(r["target_x"])
            dy = float(r["gaze_y"]) - float(r["target_y"])
            err = round((dx**2 + dy**2) ** 0.5, 2)
        out_rows.append({
            "participant_id": participant_id,
            "timestamp":      r.get("timestamp", datetime.utcnow().isoformat()),
            "point_id":       r.get("point_id", ""),
            "target_x":       r.get("target_x", ""),
            "target_y":       r.get("target_y", ""),
            "gaze_x":         round(float(r["gaze_x"]), 2) if r.get("gaze_x") is not None else "",
            "gaze_y":         round(float(r["gaze_y"]), 2) if r.get("gaze_y") is not None else "",
            "error_px":       err,
        })

    filepath = os.path.join(RAW_DIR, "calibration.csv")
    append_csv(filepath, fieldnames, out_rows)
    return jsonify({"status": "ok", "saved": len(out_rows)})


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    ensure_ssl_cert()
    print("\n" + "="*57)
    print("  Eye-Tracking Deepfake Detection Experiment")
    print("  Open https://localhost:5000 in your browser")
    print("-"*57)
    print("  NOTE: Your browser will warn about the self-signed cert.")
    print("  Click 'Advanced' → 'Proceed to localhost' to continue.")
    print("="*57 + "\n")
    app.run(debug=False, port=5000, ssl_context=(CERT_PEM, KEY_PEM))
