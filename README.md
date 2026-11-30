# 🐾 WildTrack AI

**Intelligent Animal Footprint Recognition using Deep Learning**

WildTrack AI identifies wild animal species from photos of their footprints. Upload a track photo and the system tells you the **track family** (canine, feline, bear, hoofed…) and the **most likely species** — with honest confidence scores that say *"uncertain"* when the model isn't sure.

![WildTrack AI identifying a wild turkey track](assets/screenshot.png)

## ✨ Highlights

- **Two-level prediction**, modeled on how human trackers work: a reliable 18-class *track-family* model + an 84-class *species* model that proposes a ranked top-3.
- **Honest by design**: four confidence verdicts, from "high confidence" to "uncertain — no reliable match". The app never pretends to know.
- **Roughly double the published baseline**: 39.6% species top-1 accuracy vs ≈20% reported by the dataset authors (Swin-B, ICCV 2025). Random chance is 1.2%.
- **Curated wildlife facts** for all 84 species (scientific name, habitat, distribution) kept strictly separate from model output.
- Full evaluation suite: balanced accuracy, macro-F1, per-class reports, confusion matrices, reproducibility check across two independent training runs (±1 pp).

## 📊 Results (held-out test set, evaluated once)

| Metric | Species model (84 classes) | Track-family model (18 classes) |
|---|---|---|
| Top-1 accuracy | **39.6%** | **63.1%** |
| Top-3 accuracy | 59.3% | 86.1% |
| Balanced accuracy | 35.9% | 61.0% |
| Macro F1 | 34.6% | 60.9% |

Architecture: ConvNeXt-Tiny (ImageNet-pretrained), selected by a 3-model bake-off; trained on 18,217 footprint crops cut from 7,581 photos using the dataset's bounding boxes; class-weighted loss, rotation-heavy augmentation, label smoothing, early stopping, 4-view test-time augmentation.

## 🗂️ Dataset

[AnimalClue](https://huggingface.co/datasets/risashinoda/footprint_yolo) footprint subset — Shinoda et al., *"AnimalClue: Recognizing Animals by their Traces"*, **ICCV 2025**. 7,581 real citizen-science track photos, 117 species, fixed train/val/test split (kept unchanged for fair comparison). The dataset is gated for non-commercial research/education use; images are **not** redistributed in this repository.

A data-engineering note we're proud of: the dataset's species CSV ships in random order while labels use alphabetical class IDs — a silent mismatch that would have mislabeled *every* prediction. We verified the correct mapping three independent ways before training (photo evidence, order analysis, and the class list inside the authors' own model).

## 🚀 Run it

**Online:** the app runs on Streamlit Community Cloud — see the link in the repo description.

**Locally:**

```bash
git clone https://github.com/YOUR-USERNAME/wildtrack-ai.git
cd wildtrack-ai
pip install -r requirements.txt
streamlit run app.py
```

On first start the app downloads the trained models (~200 MB) from Hugging Face. For a private model repo, provide a token: set the environment variable `HF_TOKEN`, or put `HF_TOKEN = "hf_..."` in `.streamlit/secrets.toml`.

**Best prediction results:** one clear footprint, photographed from directly above, cropped to fill most of the frame.

## ⚠️ Honest limitations

- The system only knows its 117 training species (mostly North American & European wildlife). Animals outside this list — tigers, elephants — produce low-confidence guesses, not identifications.
- Species-level footprint ID is an open research problem; treat species output as a ranked hypothesis.
- Confidence thresholds are heuristics; out-of-distribution detection remains unsolved field-wide.

## 📚 Citations

> Shinoda, R., Inoue, N., Laina, I., Rupprecht, C., Kataoka, H. — *AnimalClue: Recognizing Animals by their Traces*, ICCV 2025.
> Shinoda, R., Shiohara, K. — *OpenAnimalTracks: A Dataset for Animal Track Recognition*, ICIP 2024.
> Liu, Z. et al. — *A ConvNet for the 2020s* (ConvNeXt), CVPR 2022.

## 👩‍💻 Authors

**Drishti & Mehak** — M.Sc. Data Science, 2nd year.
Educational project; non-commercial use only (per dataset license).
