# FA-GBTD local inference web

A small stdlib HTTP server (no Flask/Gradio dependency) for the 300ep
FA-GBTD CIFAR-100 model.

## Run

From the repository root:

```bash
/home/xie/anaconda3/envs/mita/bin/python web/fa_gbtd/app.py \
  --artifact artifacts/fa_gbtd_300ep \
  --device cuda --host 127.0.0.1 --port 7860
```

Open <http://127.0.0.1:7860>.

The default is `--device auto` (CUDA if available).  The training backbone
uses MiTA attention / FlashAttention, which currently does **not** run on
CPU; use a CUDA host for inference in this repo.  The GBTD FFN is loaded with
`btd_kernel=False` so the FFN itself uses the PyTorch reference path.

## What the page provides

- Upload an arbitrary image and see the 32x32 input actually sent to the model.
- Top-5 CIFAR-100 classes with softmax probabilities.
- Random CIFAR-100 test-sample button showing the true label and prediction.
- Model card and exact configuration/metrics from the artifact.

## API sanity checks

```bash
curl http://127.0.0.1:7860/api/health
curl http://127.0.0.1:7860/api/sample | head -c 500
```

For an upload:

```bash
curl -F "file=@some_image.png" http://127.0.0.1:7860/api/predict
```

## Scope and safety

- Model is CIFAR-100 fine-label, 32x32 only (100 classes).  Arbitrary photos
  are out-of-distribution and are forced into these classes.
- Keep the server bound to localhost unless you intentionally want LAN/public
  access.  No authentication is implemented; do not expose it as a public
  service without adding limits and isolation.
- The web page is a qualitative sanity-check/demo, not a replacement for
  fixed-test-set evaluation.

## Files

- `model_loader.py` — exact model builder, CIFAR-100 eval preprocessing and
  single-image prediction.
- `export_artifact.py` — reproducible export of
  `artifacts/fa_gbtd_300ep/{model.pt,config.json,class_names.json,metrics.json}`.
- `app.py` — stdlib HTTP server and embedded HTML/CSS/JS.
