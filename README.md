# Fire and Smoke Image Classification Using Adaptive Digital Image Processing and a Lightweight Vision Transformer

Classifies a single image as **fire**, **smoke** or **normal** for indoor and outdoor scenes.
The image is cleaned with classic digital image processing (DIP) **only when it is noisy**, and then classified by a small vision transformer (MobileViT-XS).

Course project for CSE 4462 Digital Image Processing Lab, University of Liberal Arts Bangladesh (ULAB).

## Pipeline (final model: CA)

![Pipeline](docs/figures/pipeline.png)

```mermaid
flowchart TD
    I[New image, any size] --> R[1 Resize 256x256, INTER_AREA]
    R --> N[Noise estimate sigma, Immerkaer 3x3 mask]
    N --> D{2 sigma > 2.56 ?}
    D -- yes, noisy --> F[Median 3x3, then CLAHE on L]
    D -- no, clean --> K[Keep unchanged]
    F --> M[3 MobileViT-XS, trained with Gaussian noise]
    K --> M
    M --> X[4 Explanation: fire mask, smoke mask, morphology, input vs output check]
    X --> O[5 Output: fire / smoke / normal, confidence, highlight, compare image, explanation]
```

| Step | Method | Settings |
|---|---|---|
| Resize | area interpolation | 256 × 256 |
| Noise estimate | Immerkær 3 × 3 mask, σ = √(π/2) · mean\|I ∗ M\| / 6 | one convolution |
| Decision | filter only if noisy | σ > 2.56 (chosen on validation photos) |
| Denoise (noisy only) | median filter | 3 × 3 |
| Contrast (noisy only) | CLAHE on L of LAB | clip 2.0, tile 8 |
| Classifier | MobileViT-XS (timm, ImageNet weights) | trained with Gaussian noise, p 0.5, σ 5–25 |
| Fire mask (explanation) | YCbCr rule (Çelik & Demirel, 2009) | τ = 40 |
| Smoke mask (explanation) | S < 70, V > 80, dark channel above Otsu threshold | |
| Morphology (explanation) | opening + closing, remove regions < 0.1 % | 5 × 5 ellipse |
| Input vs output check | PSNR, SSIM, difference map | clean photo: PSNR 100 dB, SSIM 1.000 |

Steps 1–3 decide the answer. The masks and the input vs output check only explain it; they never change the class.

## Models compared

16 classifiers were trained (one run each, seed 42). The final model was chosen by **validation macro-F1 only**.

| Model | Idea | Val | Test in-domain | DeepQuestAI | False alarms, look-alikes |
|---|---|---|---|---|---|
| **CA (final)** | adaptive DIP + noise training | **0.917** | 0.895 | 0.900 | **2.2%** |
| CR | raw photos, no DIP | 0.916 | 0.902 | 0.900 | 3.6% |
| EM | 16 features as tokens + learned maps | 0.916 | 0.889 | 0.888 | 3.3% |
| CA3 v2 | filter chosen per noise type (corrected) | 0.914 | 0.891 | 0.891 | 3.6% |
| CM | always DIP + learned maps | 0.913 | 0.894 | 0.875 | 4.2% |
| D | 16 features joined at the end | 0.913 | 0.891 | 0.898 | 2.7% |
| E | 16 features as tokens | 0.913 | 0.895 | 0.878 | 3.6% |
| EMD | feature tokens + maps from DIP masks | 0.910 | 0.887 | 0.883 | 2.7% |
| CRN | raw photos + noise training | 0.909 | 0.891 | 0.897 | 3.6% |
| CA3 v1 | filter chosen per noise type (first run) | 0.909 | 0.888 | 0.904 | 2.7% |
| CA2 | adaptive DIP + brightness rule | 0.908 | 0.890 | 0.901 | 3.1% |
| C | always median + CLAHE | 0.908 | 0.890 | 0.883 | 3.3% |
| CN | always DIP + noise training | 0.899 | 0.887 | 0.887 | 2.9% |
| B | MobileNetV3-Small CNN | 0.886 | 0.878 | 0.856 | 3.6% |
| A (RF) | 16 DIP features, Random Forest | 0.696 | 0.711 | 0.508 | 40.8% |
| A (SVM) | 16 DIP features, SVM | 0.642 | 0.690 | 0.524 | 35.7% |

Scores are macro-F1. The 16 hand-made DIP features (colour, brightness, texture, haze, edges) are used only by models A, D, E, EM and EMD; the final model CA does not use them.

## Robustness

DeepQuestAI photos were damaged on purpose before the pipeline (nothing retrained). Macro-F1:

| Model | Clean | Dark | Blur | JPEG | Noise σ 25 | Salt-and-pepper 5% |
|---|---|---|---|---|---|---|
| **CA** | 0.900 | 0.868 | 0.889 | 0.877 | **0.815** | **0.820** |
| CR (no DIP) | 0.900 | 0.890 | 0.906 | 0.873 | 0.396 | 0.434 |
| CRN (no filter) | 0.897 | 0.878 | 0.886 | 0.886 | 0.806 | 0.441 |

CA stays at 0.81 or higher under every kind of damage.

## Data

| Role | Dataset |
|---|---|
| Train / validation / in-domain test | [D-Fire](https://github.com/gaiasd/DFireDataset) + FireAndSmoke |
| External test (new source) | [DeepQuestAI Fire-Smoke-Dataset](https://github.com/DeepQuestAI/Fire-Smoke-Dataset) |

- Labels from boxes: any fire box → fire; smoke boxes only → smoke; no box → normal.
- 157 exact copies, 9,875 near-copies and 8,119 test leaks removed. Final dataset: 41,789 photos.
- Look-alike test set: 451 hand-checked normal photos (sunset, lamp, vehicle light, glow, fog).
- Raw images are not included; download them from the sources above into `data/raw/`.

## The firesmoke package

```bash
pip install -e .
firesmoke predict my_photos --weights release/firesmoke_CA.pt --steps --out outputs/e11_predict/demo
```

```python
from firesmoke import FireSmokeDetector

det = FireSmokeDetector("release/firesmoke_CA.pt")
r = det.predict("photo.jpg")
print(r.label, r.confidence, r.sigma, r.decision)
r.save("outputs/one_photo")
```

For every photo it saves: the label and confidence, all class scores, σ and the decision, a step image, the input vs output comparison (PSNR, SSIM, difference map), the highlighted area and a short explanation. The weights file is not included in this repository.

## Reproduce

Install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) first, then:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
copy .env.example .env

python src/deep/train.py --model CA
python src/deep/probe.py --mode robust
python run.py export
```

Every run writes its config, logs, metrics, tables and figures into its own `outputs/<stage>/run_<date>_<time>/` folder and adds a line to `outputs/LEDGER.md`. Runs never overwrite earlier runs.

## License

Code: MIT. Datasets keep their original licenses.
