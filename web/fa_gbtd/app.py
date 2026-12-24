#!/usr/bin/env python3
"""Tiny localhost inference web for the FA-GBTD 300ep model.

Stdlib-only HTTP server (no Flask/Gradio dependency).  It serves a small HTML
page, an upload API, and a random CIFAR-100 test-sample API.

Run from anywhere:
    /home/xie/anaconda3/envs/mita/bin/python web/fa_gbtd/app.py
"""

from __future__ import annotations

import argparse
import base64
import cgi
import io
import json
import random
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from PIL import Image
from torchvision import datasets as tvd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from model_loader import load_artifact, predict  # noqa: E402

MAX_UPLOAD = 12 * 1024 * 1024


def b64_image(image: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return "data:image/%s;base64,%s" % (fmt.lower(), base64.b64encode(buf.getvalue()).decode())


def make_payload(result):
    return {
        "topk": result["topk"],
        "processed": b64_image(result["processed"]),
    }


def build_html(config, class_names):
    m = config["metrics"]
    official = m["official_training_log"]
    reeval = m["artifact_reeval"]
    model_args = config["model_args"]
    return """<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FA-GBTD 300ep · CIFAR-100 demo</title>
<style>
:root { --bg:#f6f7fb; --card:#fff; --ink:#1b2130; --muted:#667085; --line:#e4e8ef; --accent:#3157d5; --accent2:#eef2ff; }
* { box-sizing: border-box; }
body { margin:0; font-family: Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; background:var(--bg); color:var(--ink); }
.wrap { max-width: 1060px; margin: 0 auto; padding: 28px 18px 60px; }
h1 { font-size: 25px; margin: 0 0 4px; letter-spacing:-.02em; }
.sub { color:var(--muted); margin:0 0 20px; }
.grid { display:grid; grid-template-columns: 1.25fr .9fr; gap:16px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:18px; box-shadow:0 2px 10px rgba(20,30,60,.04); }
.card h2 { font-size:16px; margin:0 0 12px; }
.drop { border:1.5px dashed #b8c2d6; border-radius:12px; padding:18px; text-align:center; background:#fbfcff; }
.drop input[type=file] { max-width:100%; }
button { border:0; border-radius:9px; padding:10px 14px; background:var(--accent); color:#fff; font-weight:600; cursor:pointer; }
button.alt { background:var(--accent2); color:#24409d; }
button:disabled { opacity:.55; cursor:not-allowed; }
.row { display:flex; gap:10px; flex-wrap:wrap; align-items:center; margin-top:12px; }
.imgs { display:grid; grid-template-columns: 1fr 1fr; gap:12px; margin-top:16px; }
.imgbox { border:1px solid var(--line); border-radius:10px; padding:8px; background:#fff; }
.imgbox img { width:100%; height:180px; object-fit:contain; background:#f1f3f8; border-radius:6px; display:block; }
.cap { font-size:12px; color:var(--muted); margin-top:6px; }
.bars { margin-top:16px; }
.barline { margin:10px 0; }
.barhead { display:flex; justify-content:space-between; gap:10px; font-size:14px; }
.bar { height:9px; background:#e9edf5; border-radius:99px; overflow:hidden; margin-top:5px; }
.fill { height:100%; background:linear-gradient(90deg,#5b79e6,#3157d5); border-radius:99px; }
.note { color:var(--muted); font-size:12.5px; line-height:1.65; }
.kv { display:grid; grid-template-columns: 1fr 1fr; gap:8px 14px; font-size:13px; margin-top:8px; }
.kv div:nth-child(odd) { color:var(--muted); }
.tag { display:inline-block; padding:3px 8px; border-radius:99px; background:#eaf7ef; color:#087443; font-size:12px; font-weight:600; }
.bad { background:#fff0f0; color:#a51d2d; }
pre { white-space:pre-wrap; word-break:break-word; font-size:12px; background:#f7f8fb; padding:10px; border-radius:8px; border:1px solid var(--line); }
@media (max-width: 800px) { .grid { grid-template-columns:1fr; } }
</style>
</head>
<body>
<div class="wrap">
  <h1>FA-GBTD · Feature Attention</h1>
  <p class="sub">300 epoch CIFAR-100 checkpoint · <span class="tag">model-only artifact</span></p>
  <div class="grid">
    <div class="card">
      <h2>试一试</h2>
      <div class="drop">
        <input id="file" type="file" accept="image/*">
        <div class="row">
          <button id="go" onclick="upload()">识别这张图</button>
          <button class="alt" onclick="sample()">随机一张 CIFAR-100 测试图</button>
          <span id="status" class="note"></span>
        </div>
      </div>
      <div class="imgs">
        <div class="imgbox"><img id="orig" alt="原图"><div class="cap">上传原图</div></div>
        <div class="imgbox"><img id="proc" alt="模型输入"><div class="cap">模型实际输入（32×32）</div></div>
      </div>
      <div style="margin-top:12px" id="trueline" class="note"></div>
      <div class="bars" id="bars"></div>
    </div>
    <div class="card">
      <h2>模型卡</h2>
      <div class="note">只在 CIFAR-100 的 100 个细类、32×32 输入上训练。任意照片会被缩到 32×32 并强制分到 100 类之一；这不是开放世界检测器。</div>
      <div class="kv">
        <div>Acc@1</div><div>__ACC1__%</div>
        <div>Acc@5</div><div>__ACC5__%</div>
        <div>test loss</div><div>__LOSS__</div>
        <div>参数量</div><div>__PARAMS__</div>
        <div>训练时间</div><div>__TIME__</div>
        <div>配置</div><div>pre512 · n4 · w256 · B6 · r17</div>
      </div>
      <div class="note" style="margin-top:12px">官方向志：Acc@1 __ACC1__ / Acc@5 __ACC5__；导出后复评：Acc@1 __REACC__ / Acc@5 __REACC5__。预印稿/复现实验仍以固定测试集指标为准。</div>
      <div class="note" style="margin-top:8px">权重：<code>artifacts/fa_gbtd_300ep/model.pt</code><br>推理走 PyTorch reference 路径，不依赖 Triton/CUDA。</div>
      <details style="margin-top:12px"><summary class="note">配置与局限</summary><pre>__CONFIG__</pre></details>
    </div>
  </div>
  <p class="note" style="margin-top:16px">输入预处理：CIFAR eval 为 ToTensor + CIFAR-100 归一化；任意图先做中心 fit 到 32×32。Top-5 概率为 softmax 输出，未做温度校准。</p>
</div>
<script>
let lastFile = null;
function setStatus(s){ document.getElementById('status').textContent = s; }
function render(data){
  document.getElementById('proc').src = data.processed;
  const bars = document.getElementById('bars');
  bars.innerHTML = '';
  data.topk.forEach(x => {
    const d = document.createElement('div'); d.className='barline';
    d.innerHTML = `<div class="barhead"><span>${x.rank}. ${x.label}</span><span>${(x.prob*100).toFixed(1)}%</span></div><div class="bar"><div class="fill" style="width:${Math.min(100,x.prob*100)}%"></div></div>`;
    bars.appendChild(d);
  });
}
async function upload(){
  const f = document.getElementById('file').files[0];
  if(!f){ setStatus('先选一张图片'); return; }
  document.getElementById('orig').src = URL.createObjectURL(f);
  document.getElementById('trueline').textContent = '';
  setStatus('推理中…');
  const fd = new FormData(); fd.append('file', f);
  try {
    const r = await fetch('/api/predict', {method:'POST', body:fd});
    const j = await r.json();
    if(!r.ok) throw new Error(j.error || ('HTTP '+r.status));
    render(j); setStatus('完成');
  } catch(e){ setStatus('失败: '+e.message); }
}
async function sample(){
  setStatus('抽一张测试图并推理…');
  document.getElementById('trueline').textContent = '';
  try {
    const r = await fetch('/api/sample');
    const j = await r.json();
    if(!r.ok) throw new Error(j.error || ('HTTP '+r.status));
    document.getElementById('orig').src = j.image;
    document.getElementById('trueline').innerHTML = '真实标签：<b>'+j.true_label+'</b>　·　预测：<b>'+j.topk[0].label+'</b>';
    render(j); setStatus('完成');
  } catch(e){ setStatus('失败: '+e.message); }
}
</script>
</body></html>""".replace("__ACC1__", str(official["acc1"])).replace("__ACC5__", str(official["acc5"])).replace("__LOSS__", str(official["loss"])).replace("__PARAMS__", f'{official["params"]:,}').replace("__TIME__", str(official["training_time"])).replace("__REACC__", str(round(reeval["acc1"], 3))).replace("__REACC5__", str(round(reeval["acc5"], 3))).replace("__CONFIG__", json.dumps(model_args, indent=2))


class Handler(BaseHTTPRequestHandler):
    server_version = "FAGBTDDemo/1.0"
    model = None
    config = None
    class_names = None
    device = None
    test_ds = None
    lock = None

    def log_message(self, fmt, *args):
        sys.stderr.write("[%s] %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

    def _send_json(self, code, obj):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, html):
        raw = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send_html(build_html(self.config, self.class_names))
            return
        if self.path.startswith("/api/sample"):
            self._sample()
            return
        if self.path == "/api/health":
            self._send_json(200, {"ok": True, "artifact": self.config.get("name")})
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/api/predict":
            self._send_json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_UPLOAD:
            self._send_json(413, {"error": "file too large or empty"})
            return
        try:
            form = cgi.FieldStorage(
                fp=self.rfile,
                headers=self.headers,
                environ={
                    "REQUEST_METHOD": "POST",
                    "CONTENT_TYPE": self.headers.get("Content-Type", ""),
                    "CONTENT_LENGTH": str(length),
                },
            )
            item = form["file"]
            raw = item.file.read()
            image = Image.open(io.BytesIO(raw)).convert("RGB")
            with self.lock:
                result = predict(self.model, self.class_names, image, device=self.device)
            self._send_json(200, make_payload(result))
        except Exception as e:
            self._send_json(400, {"error": str(e)})

    def _sample(self):
        try:
            idx = random.randrange(len(self.test_ds))
            image, label = self.test_ds[idx]
            if not isinstance(image, Image.Image):
                image = Image.fromarray(image)
            with self.lock:
                result = predict(self.model, self.class_names, image, device=self.device)
            payload = make_payload(result)
            payload["image"] = b64_image(image)
            payload["true_label"] = self.class_names[int(label)]
            payload["sample_index"] = int(idx)
            self._send_json(200, payload)
        except Exception as e:
            self._send_json(400, {"error": str(e)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", default=str(ROOT / "artifacts/fa_gbtd_300ep"))
    ap.add_argument("--data-path", default="/home/xie/data/cifar100")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-sample", action="store_true")
    args = ap.parse_args()

    device = None if args.device == "auto" else args.device
    model, config, class_names = load_artifact(args.artifact, device=device, use_kernel=False)
    Handler.model = model
    Handler.config = config
    Handler.class_names = class_names
    Handler.device = next(model.parameters()).device
    Handler.lock = __import__("threading").Lock()
    if not args.no_sample:
        Handler.test_ds = tvd.CIFAR100(args.data_path, train=False, download=False)
    print("Loaded", args.artifact, "on", Handler.device, "classes", len(class_names), flush=True)
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print("Open http://%s:%d" % (args.host, args.port), flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
