"""
WildTrack AI — Intelligent Animal Footprint Recognition
Streamlit web application (dark forest theme).

Run with:  streamlit run app.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import predictor as pred_mod
from predictor import WildTrackPredictor, InvalidImage, artifacts_present

APP_DIR = Path(__file__).parent
DATA = APP_DIR / "data"
ART = APP_DIR / "artifacts"

# ------------------------------------------------- theme (light nature) ----
GREEN = "#008a17"          # chart bars / accents (validated for light surfaces)
GREEN_DIM = "#2e7d44"
GREEN_TEXT = "#006c10"     # green that is comfortably readable as text on white
SURFACE = "#ffffff"
INK = "#1d2a21"
INK_2 = "#5c6e61"
AMBER = "#9a6b00"          # warning accent (readable on white)
RED = "#b8432f"            # uncertain accent

st.set_page_config(page_title="WildTrack AI", page_icon="🐾", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown(f"""
<style>
  .stApp {{ background: radial-gradient(1200px 600px at 20% -10%, #e7f1e2 0%, #f6faf4 55%); }}
  section[data-testid="stSidebar"] {{
      background: linear-gradient(180deg, #eaf2e6 0%, #f3f8f0 100%);
      border-right: 1px solid rgba(29,42,33,0.10);
  }}
  .wt-hero {{
      padding: 1.6rem 2rem; border-radius: 18px;
      background: linear-gradient(135deg, #dcecd4 0%, #f0f7ec 60%);
      border: 1px solid rgba(46,125,68,0.30);
      margin-bottom: 1.2rem;
  }}
  .wt-hero h1 {{ margin: 0; font-size: 2.1rem; color: {INK}; letter-spacing: 0.5px; }}
  .wt-hero p  {{ margin: 0.4rem 0 0 0; color: {INK_2}; font-size: 1.0rem; }}
  .wt-card {{
      padding: 1.1rem 1.3rem; border-radius: 14px; background: {SURFACE};
      border: 1px solid rgba(29,42,33,0.10); margin-bottom: 1rem;
      box-shadow: 0 1px 3px rgba(29,42,33,0.06);
  }}
  .wt-card h3 {{ margin-top: 0; }}
  .wt-badge {{
      display: inline-block; padding: 0.15rem 0.65rem; border-radius: 999px;
      font-size: 0.8rem; font-weight: 600; margin-right: 0.4rem;
  }}
  .wt-badge.green {{ background: rgba(0,138,23,0.10); color: {GREEN_TEXT}; border: 1px solid {GREEN_DIM}; }}
  .wt-badge.amber {{ background: rgba(154,107,0,0.10); color: {AMBER}; border: 1px solid {AMBER}; }}
  .wt-badge.red   {{ background: rgba(184,67,47,0.10); color: {RED}; border: 1px solid {RED}; }}
  .wt-stat {{ text-align: center; padding: 0.9rem 0.4rem; border-radius: 14px;
             background: {SURFACE}; border: 1px solid rgba(29,42,33,0.10);
             box-shadow: 0 1px 3px rgba(29,42,33,0.06); }}
  .wt-stat .v {{ font-size: 1.7rem; font-weight: 700; color: {GREEN_TEXT}; }}
  .wt-stat .l {{ font-size: 0.82rem; color: {INK_2}; margin-top: 0.15rem; }}
  div[data-testid="stFileUploader"] {{
      border: 2px dashed rgba(46,125,68,0.45); border-radius: 14px; padding: 0.6rem;
      background: rgba(46,125,68,0.05);
  }}
  .stTabs [data-baseweb="tab-highlight"] {{ background-color: {GREEN_DIM}; }}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- data ----
# Cloud bootstrap: fetch the trained models from Hugging Face on first start
# (they are too large for GitHub). Needs HF_TOKEN in Streamlit secrets.
if not artifacts_present() and "wt_dl_failed" not in st.session_state:
    try:
        with st.spinner("First start — downloading the trained models (~200 MB, one time)…"):
            pred_mod.ensure_artifacts()
    except Exception as e:
        st.session_state["wt_dl_failed"] = str(e)
    if artifacts_present():
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()

@st.cache_resource
def get_predictor():
    return WildTrackPredictor() if artifacts_present() else None

@st.cache_data
def load_json(name, where="data"):
    p = (DATA if where == "data" else ART) / name
    return json.load(open(p)) if p.exists() else None

wildlife = load_json("wildlife_info.json")
distribution = load_json("class_distribution.json")
groups_map = load_json("track_groups.json")["groups"]
metrics = load_json("metrics.json", where="artifacts")

def disp_name(species):
    e = wildlife["species"].get(species, {})
    return e.get("display_name", species)


def hero(title, subtitle):
    st.markdown(f'<div class="wt-hero"><h1>🐾 {title}</h1><p>{subtitle}</p></div>',
                unsafe_allow_html=True)


def confidence_bar_chart(items, title):
    """Horizontal bar chart of up to 3 candidate probabilities (single hue)."""
    names = [i["label"] for i in items][::-1]
    vals = [i["prob"] * 100 for i in items][::-1]
    fig = go.Figure(go.Bar(
        x=vals, y=names, orientation="h",
        marker=dict(color=GREEN, cornerradius=4),
        text=[f"{v:.1f}%" for v in vals], textposition="outside",
        textfont=dict(color=INK), width=0.55,
        hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=INK_2)),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK, family="system-ui, sans-serif"),
        xaxis=dict(range=[0, 115], showgrid=True, gridcolor="rgba(29,42,33,0.10)",
                   ticksuffix="%", color=INK_2, zeroline=False),
        yaxis=dict(color=INK), height=60 + 55 * len(items),
        margin=dict(l=10, r=10, t=40, b=10), showlegend=False,
    )
    return fig


# ---------------------------------------------------------------- pages ----
def page_identify():
    hero("WildTrack AI", "Upload a photo of an animal footprint — the AI identifies "
                         "the track type and the most likely species.")

    predictor = get_predictor()
    if predictor is None:
        st.warning("**Demo mode — trained models not installed yet.** Run the Colab "
                   "training notebook, then place the contents of `wildtrack_results.zip` "
                   "into the `app/artifacts/` folder. Upload validation still works below.",
                   icon="🧪")

    left, right = st.columns([5, 7], gap="large")
    with left:
        st.markdown("#### 📷 Upload a footprint photo")
        file = st.file_uploader("Drop a JPG/PNG/WebP photo of a single track",
                                type=["jpg", "jpeg", "png", "webp"],
                                label_visibility="collapsed")
        st.caption("Best results: one clear footprint, photographed from directly "
                   "above, filling most of the frame.")
        img = None
        if file is not None:
            try:
                img = WildTrackPredictor.open_image(file)
                st.image(img, caption=f"Your upload — {img.width}×{img.height}px",
                         width='stretch')
            except InvalidImage as e:
                st.error(f"**Can't use this image.** {e.reason}", icon="🚫")

    with right:
        if img is None:
            st.markdown('<div class="wt-card"><h3>How it works</h3>'
                        "<p>1️⃣ A <b>track-group model</b> (18 track families, trained on all "
                        "7,500+ AnimalClue photos) decides what <i>kind</i> of track this is."
                        "<br>2️⃣ A <b>species model</b> (84 species) proposes the exact animal."
                        "<br>3️⃣ You get both answers with honest confidence scores — when the "
                        "model is unsure, it says so.</p></div>", unsafe_allow_html=True)
            if wildlife:
                st.markdown('<div class="wt-card"><h3>While you choose a photo…</h3>'
                            f"<p>💡 <b>Canine or feline?</b> {wildlife['groups']['Feline (cat family)']['track_notes']}"
                            "</p></div>", unsafe_allow_html=True)
            return
        if predictor is None:
            st.info("The image is valid ✅ — install the trained models to get predictions.")
            return

        with st.spinner("Analyzing the track…"):
            res = predictor.predict(img)
        show_results(res)


def show_results(res):
    g1 = res["group_top3"][0]
    s1 = res["species_top3"][0]
    verdict = res["verdict"]

    if verdict == "confident":
        st.markdown(f'<div class="wt-card" style="border-color:{GREEN_DIM};">'
                    f'<span class="wt-badge green">HIGH CONFIDENCE</span>'
                    f'<h2 style="margin:0.4rem 0 0 0;">{disp_name(s1["name"])}</h2>'
                    f'<p style="color:{INK_2};margin:0.2rem 0 0 0;">{g1["name"]} · '
                    f'species confidence {res["species_conf"]*100:.0f}%</p></div>',
                    unsafe_allow_html=True)
    elif verdict == "group_confident":
        st.markdown(f'<div class="wt-card" style="border-color:{GREEN_DIM};">'
                    f'<span class="wt-badge green">TRACK TYPE IDENTIFIED</span>'
                    f'<span class="wt-badge amber">SPECIES UNCERTAIN</span>'
                    f'<h2 style="margin:0.4rem 0 0 0;">{g1["name"]}</h2>'
                    f'<p style="color:{INK_2};margin:0.2rem 0 0 0;">Most likely species: '
                    f'<b>{disp_name(s1["name"])}</b> ({res["species_conf"]*100:.0f}% — treat as a '
                    f'best guess, not an identification)</p></div>', unsafe_allow_html=True)
    elif verdict == "tentative":
        st.markdown(f'<div class="wt-card" style="border-color:{AMBER};">'
                    f'<span class="wt-badge amber">LOW CONFIDENCE</span>'
                    f'<h2 style="margin:0.4rem 0 0 0;">Possibly: {g1["name"]}</h2>'
                    f'<p style="color:{INK_2};margin:0.2rem 0 0 0;">The model leans toward '
                    f'<b>{disp_name(s1["name"])}</b> but the evidence is weak. The photo may be '
                    f'unclear, or the animal may not be in the 117 species this system knows.</p>'
                    f'</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="wt-card" style="border-color:{RED};">'
                    f'<span class="wt-badge red">UNCERTAIN — NO RELIABLE MATCH</span>'
                    f'<p style="margin:0.5rem 0 0 0;">The model cannot identify this track with '
                    f'any useful confidence. Common reasons: the print is faint or partial, the '
                    f'photo is taken at an angle, multiple overlapping tracks, or the animal is '
                    f'<b>not among the 117 species</b> in the training data (see Dataset page). '
                    f'The candidates below are shown for transparency only.</p></div>',
                    unsafe_allow_html=True)

    if not res["consistent"] and verdict in ("confident", "group_confident"):
        st.caption("⚠️ Note: the two models disagree slightly — the species guess belongs to a "
                   "different track family than the group model chose. Trust the track type over "
                   "the species in this case.")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(confidence_bar_chart(
            [{"label": g["name"], "prob": g["prob"]} for g in res["group_top3"]],
            "Track type — top 3"), width='stretch')
    with c2:
        st.plotly_chart(confidence_bar_chart(
            [{"label": disp_name(s["name"]), "prob": s["prob"]} for s in res["species_top3"]],
            "Species — top 3"), width='stretch')

    # ---------------- wildlife info panel (curated facts, not AI output) ----
    st.markdown("### 🌿 Wildlife information")
    st.caption("Curated reference facts — maintained separately from the AI model's output.")
    tabs = st.tabs([f"🐾 {disp_name(s['name'])}" for s in res["species_top3"]] + ["🧭 Track type"])
    for tab, s in zip(tabs[:-1], res["species_top3"]):
        info = wildlife["species"].get(s["name"])
        with tab:
            if info is None:
                st.write("No curated entry for this species.")
                continue
            a, b = st.columns([1, 1])
            a.markdown(f"**Scientific name:** *{info['sci']}*  \n"
                       f"**Track family:** {s['group']}  \n"
                       f"**Habitat:** {info['habitat']}")
            b.markdown(f"**Distribution:** {info['range']}  \n"
                       f"**About:** {info['about']}")
    with tabs[-1]:
        ginfo = wildlife["groups"].get(g1["name"], {})
        st.markdown(f"**{g1['name']}** — {ginfo.get('members_hint','')}")
        st.markdown(f"🔍 **How trackers recognize it:** {ginfo.get('track_notes','—')}")


def page_performance():
    hero("Model Performance", "Every number below comes from the held-out test set, "
                              "evaluated exactly once after model selection.")
    if metrics is None:
        st.info("No metrics yet — run the Colab training notebook and copy "
                "`wildtrack_results.zip` contents into `app/artifacts/`.", icon="📊")
        return

    ms, mg = metrics["species_model"], metrics["group_model"]
    st.markdown(f"**Architecture:** `{metrics['best_backbone']}` (selected by validation "
                f"bake-off) · input {metrics['img_size']}px · 4-view test-time augmentation")

    st.markdown("#### 🧭 Track-group model — 18 classes")
    cols = st.columns(4)
    for col, (label, key) in zip(cols, [("Top-1 accuracy", "top1_accuracy"),
                                        ("Top-3 accuracy", "top3_accuracy"),
                                        ("Balanced accuracy", "balanced_accuracy"),
                                        ("Macro F1", "macro_f1")]):
        col.markdown(f'<div class="wt-stat"><div class="v">{mg[key]*100:.1f}%</div>'
                     f'<div class="l">{label}</div></div>', unsafe_allow_html=True)

    st.markdown("#### 🐾 Species model — 84 classes")
    cols = st.columns(4)
    for col, (label, key) in zip(cols, [("Top-1 accuracy", "top1_accuracy"),
                                        ("Top-3 accuracy", "top3_accuracy"),
                                        ("Top-5 accuracy", "top5_accuracy"),
                                        ("Balanced accuracy", "balanced_accuracy")]):
        col.markdown(f'<div class="wt-stat"><div class="v">{ms[key]*100:.1f}%</div>'
                     f'<div class="l">{label}</div></div>', unsafe_allow_html=True)
    st.caption(f"Macro precision {ms['macro_precision']*100:.1f}% · macro recall "
               f"{ms['macro_recall']*100:.1f}% · macro F1 {ms['macro_f1']*100:.1f}% · "
               f"weighted F1 {ms['weighted_f1']*100:.1f}% · published AnimalClue baseline "
               f"(Swin-B, all 117 species): ≈20% top-1.")

    tab1, tab2, tab3, tab4 = st.tabs(["📈 Training curves", "🧩 Confusion matrices",
                                      "📋 Per-class results", "⚖️ Model comparison"])
    plots = ART / "plots"
    with tab1:
        for f, cap in [("curves_species.png", "Species model"),
                       ("curves_group.png", "Track-group model")]:
            if (plots / f).exists():
                st.image(str(plots / f), caption=cap, width='stretch')
    with tab2:
        for f, cap in [("confusion_group.png", "Track groups (18×18, row-normalized)"),
                       ("confusion_species.png", "Species (84×84 — zoom in; look for the "
                        "fox↔coyote and cat↔bobcat neighborhoods)")]:
            if (plots / f).exists():
                st.image(str(plots / f), caption=cap, width='stretch')
    with tab3:
        for f, cap in [("per_class_species.csv", "Species"), ("per_class_group.csv", "Groups")]:
            if (ART / f).exists():
                st.markdown(f"**{cap}**")
                df = pd.read_csv(ART / f).sort_values("f1", ascending=False)
                st.dataframe(df, width='stretch', height=350)
    with tab4:
        if (ART / "model_comparison.csv").exists():
            st.dataframe(pd.read_csv(ART / "model_comparison.csv"),
                         width='stretch')
            st.caption("Validation-set bake-off (8 epochs each). The winner was then "
                       "fully trained; the test set played no part in this choice.")


def page_dataset():
    hero("Dataset Overview", "AnimalClue footprint subset — 7,581 real track photos, "
                             "117 species, ICCV 2025.")
    c = st.columns(4)
    stats = [("7,581", "photos (fixed train/val/test split)"),
             ("117", "species, 18 track groups"),
             ("84", "species in the species model (≥15 train images)"),
             ("≈20%", "published species top-1 baseline (hard problem!)")]
    for col, (v, l) in zip(c, stats):
        col.markdown(f'<div class="wt-stat"><div class="v">{v}</div><div class="l">{l}</div></div>',
                     unsafe_allow_html=True)
    st.markdown("")

    st.markdown('<div class="wt-card"><h3>Where the data comes from</h3><p>'
                'The <b>AnimalClue</b> dataset (Shinoda et al., ICCV 2025) collects wildlife '
                'traces — footprints, feathers, bones, eggs, feces — from citizen-science photos. '
                'This project uses the <b>footprint subset</b>: photos of real tracks in mud, snow '
                'and sand, each annotated with bounding boxes. We crop every footprint from its '
                'photo (plus a 15% margin) and train classifiers on the crops. The species list is '
                'mostly North American and European wildlife — animals outside it (e.g. tiger, '
                'elephant) <b>cannot</b> be identified and will produce low-confidence guesses.'
                '</p></div>', unsafe_allow_html=True)

    # class distribution explorer
    df = pd.DataFrame(distribution)
    df["kept"] = df["train"] >= 15
    group_rows = []
    for g, members in groups_map.items():
        sub = df[df.species.isin(members)]
        group_rows.append({"Track group": g, "Species": len(sub),
                           "In species model": int(sub.kept.sum()),
                           "Train images": int(sub.train.sum()),
                           "Test images": int(sub.test.sum())})
    st.markdown("#### The 18 track groups")
    st.dataframe(pd.DataFrame(group_rows).sort_values("Train images", ascending=False),
                 width='stretch', hide_index=True)

    st.markdown("#### Explore species by group")
    gsel = st.selectbox("Track group", sorted(groups_map.keys()))
    sub = df[df.species.isin(groups_map[gsel])].sort_values("train", ascending=False)
    sub_show = sub[["species", "family", "train", "valid", "test", "kept"]].rename(
        columns={"species": "Species", "family": "Family", "train": "Train",
                 "valid": "Val", "test": "Test", "kept": "Species-level ID"})
    st.dataframe(sub_show, width='stretch', hide_index=True)
    st.caption("“Species-level ID” = enough data (≥15 train images) for the species model. "
               "Rarer species are still recognized at track-group level.")


def page_about():
    hero("About WildTrack AI", "An honest deep-learning system for wildlife track "
                               "identification.")
    st.markdown("""
<div class="wt-card">
<h3>🎯 What this project does</h3>
<p>WildTrack AI identifies wild animals from photographs of their footprints. It uses a
<b>two-level design</b> inspired by how human trackers work: first determine the track
<i>family</i> (canine, feline, hoofed, …) — which can be done reliably — then propose the
exact species as a ranked best guess with honest confidence.</p>
</div>

<div class="wt-card">
<h3>🔬 Methodology</h3>
<p>
• <b>Data:</b> AnimalClue footprint subset (ICCV 2025) — 7,581 photos, YOLO boxes, fixed splits.<br>
• <b>Label verification:</b> the class-ID → species mapping was independently verified three ways
(a labeled photo, alphabetical-order analysis, and the class list inside the authors' own model) —
catching a mismatch that would have silently mislabeled every prediction.<br>
• <b>Preparation:</b> every footprint cropped via its bounding box + 15% margin.<br>
• <b>Models:</b> three ImageNet-pretrained backbones compared (ResNet-50, EfficientNetV2-S,
ConvNeXt-Tiny); the winner fine-tuned with class-weighted loss, label smoothing, rotation-heavy
augmentation and early stopping.<br>
• <b>Evaluation:</b> the test set was opened exactly once, after all decisions; metrics emphasize
balanced accuracy and macro-F1 because the data is heavily imbalanced.
</p>
</div>

<div class="wt-card">
<h3>⚠️ Honest limitations</h3>
<p>
• Species-level footprint ID is an <b>open research problem</b> — the dataset's authors reached
only ≈20% top-1 across all 117 species. Treat species output as a ranked hypothesis.<br>
• The system only knows its 117 training species (mostly North America + Europe). Unknown animals
produce <i>plausible-looking but wrong</i> candidates — the confidence warnings exist for this.<br>
• Confidence scores are calibrated-ish, not guarantees; out-of-distribution detection is unsolved.
</p>
</div>

<div class="wt-card">
<h3>📚 Citations &amp; license</h3>
<p>
Shinoda, R. et al. <i>"AnimalClue: Recognizing Animals by their Traces."</i> ICCV 2025.<br>
Shinoda, R., Shiohara, K. <i>"OpenAnimalTracks: A Dataset for Animal Track Recognition."</i> ICIP 2024.<br>
Dataset gated for non-commercial research/education. Wildlife facts curated separately from
model output; track-identification notes follow standard field-guide knowledge.
</p>
</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- shell ----
with st.sidebar:
    st.markdown(f"<h2 style='color:{GREEN_TEXT};margin-bottom:0'>🐾 WildTrack AI</h2>"
                f"<p style='color:{INK_2};font-size:0.85rem;margin-top:0.2rem'>"
                f"Footprint → species, honestly.</p>", unsafe_allow_html=True)
    page = st.radio("Navigate", ["🔍 Identify Track", "📊 Model Performance",
                                 "🗺️ Dataset Overview", "ℹ️ About"],
                    label_visibility="collapsed")
    st.markdown("---")
    model_ok = artifacts_present()
    st.markdown(f"**Model status:** {'🟢 loaded' if model_ok else '🟡 demo mode'}")
    if metrics:
        st.caption(f"Backbone: {metrics['best_backbone']} · "
                   f"group top-1 {metrics['group_model']['top1_accuracy']*100:.0f}% · "
                   f"species top-3 {metrics['species_model']['top3_accuracy']*100:.0f}%")
    st.caption("Data: AnimalClue (ICCV 2025) · Educational use")

{"🔍 Identify Track": page_identify, "📊 Model Performance": page_performance,
 "🗺️ Dataset Overview": page_dataset, "ℹ️ About": page_about}[page]()
