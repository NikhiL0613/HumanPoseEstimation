# app/server.py
"""
Web front end for the pose model. Standard library only (no extra installs).
Run from the repo root:   python -m app.server        then open http://localhost:8600
"""
import io
import json
import os
import time
from http.server import HTTPServer, BaseHTTPRequestHandler

import torch
from PIL import Image, ImageOps
from torchvision import transforms

from configs.config import Config
from models.pose_model import PoseEstimationModel
from inference.visualize import KEYPOINT_NAMES, SKELETON

HERE = os.path.dirname(__file__)
PORT = int(os.environ.get("PORT", 8600))
MAX_UPLOAD = 15 * 1024 * 1024  # 15 MB

config = Config()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PoseEstimationModel(pretrained=False)
model.load_state_dict(torch.load(config.WEIGHTS_PATH, map_location="cpu", weights_only=True)["model_state_dict"])
model.to(device).eval()
with torch.inference_mode():  # warm up CUDA so the first photo shows real speed, not setup time
    for _ in range(3):
        model(torch.zeros(1, 3, *config.IMAGE_SIZE, device=device)).cpu()
# Same preprocessing as app/streamlit_app.py: the whole image squeezed to 256x192.
transform = transforms.Compose([
    transforms.Resize(config.IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def predict(image_bytes):
    # exif_transpose: phone photos are stored sideways; the browser shows them upright, so must we.
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
    x = transform(image).unsqueeze(0).to(device)
    start = time.perf_counter()
    with torch.inference_mode():
        kps = model(x)[0].float().cpu().tolist()   # .cpu() waits for the GPU, so the timing is real
    ms = (time.perf_counter() - start) * 1000
    return {"keypoints": kps, "names": KEYPOINT_NAMES, "skeleton": SKELETON,
            "inference_ms": round(ms, 1), "width": image.width, "height": image.height}


def metrics():
    try:
        with open(os.path.join(config.RESULTS_DIR, "evaluation_results.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            with open(os.path.join(HERE, "web", "index.html"), "rb") as f:
                return self._send(200, f.read(), "text/html; charset=utf-8")
        if path == "/api/metrics":
            return self._send(200, metrics())
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path.split("?", 1)[0] != "/api/predict":
            return self._send(404, {"error": "not found"})
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= MAX_UPLOAD:
            return self._send(413, {"error": "Image must be under 15 MB."})
        try:
            return self._send(200, predict(self.rfile.read(length)))
        except Exception:
            return self._send(400, {"error": "That file couldn't be read as an image."})

    def log_message(self, fmt, *args):  # keep the terminal quiet
        pass


if __name__ == "__main__":
    print(f"Pose model on {device}. Open http://localhost:{PORT}")
    # ponytail: one thread on purpose. PyTorch spends ~45 ms setting up each new thread (measured:
    # 10 ms -> 55 ms per photo), and there is one GPU anyway. Use a worker queue if many people share it.
    HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
