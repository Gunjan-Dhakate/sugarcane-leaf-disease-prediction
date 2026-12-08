import io
from pathlib import Path
import sys
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from disease_service import build_benchmark_report, predict_leaf_image


def test_sugarcane_service_and_report():
    html_path = build_benchmark_report(ROOT)
    assert html_path.exists()

    img = Image.new("RGB", (224, 224), color=(34, 139, 34))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    res = predict_leaf_image(buf.getvalue())
    assert res["predicted_class"] == "Healthy"
    assert abs(sum(res["probabilities"].values()) - 1.0) < 0.02
