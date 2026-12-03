# CtrlFaultAI

Research implementation of **Optimized Fault Detection and Classification in Electric Controllers Using CtrlFaultAI: An AI-Enabled Framework**.

## Quick start

Use Python 3.10–3.12 with an appropriate PyTorch build for your device. From the extracted repository:

```bash
pip install -r requirements.txt
python -m pytest -q
python run_pipeline.py --profile smoke --dataset synthetic
python deploy.py benchmark
python deploy.py stream
```

For the baseline, ablation, optimizer and noise suite, add `--suite`. The `colab` and `research` profiles use larger search budgets. The full research profile evaluates 25 wolves across 50 evaluated populations (1,250 candidates), ten epochs per candidate and up to 200 final epochs for five seeds. This is computationally expensive. Set `--seed 42` to run only one seed. All commands run from the repository root.

## Data

The manuscript names three sources, but does not establish downloadable accessions or native schemas. No real datasets are distributed or automatically substituted. Convert verified recordings to CSV with any consistent subset of `voltage,current,vibration,temperature` columns. Each file represents one independent recording/group; merge repeated group recordings only if doing so preserves temporal continuity. Ensure independent machine/session identities across groups. Create a CSV manifest:

```csv
path,group,label,fs,condition
recordings/run001.csv,machine01_session01,normal,12000,load1
recordings/run002.csv,machine02_session01,mechanical,12000,load2
```

Supply sufficient independent recordings per class for stratified 70/15/15 splitting (at least roughly 14 recommended). Use labels `normal`, `short_circuit`, `open_circuit`, `mechanical`, `thermal`, `mixed`, or IDs 0–5. Do not map unsupported labels to unrelated fault classes. All recordings in a run need identical channel order and comparable units. Match sample rates across recordings when required using an independently validated anti-alias resampling pipeline. Default research windows are 1024 samples, stride 512, eight consecutive windows (minimum 4608 samples per recording); smoke uses shorter windows. Optional `thermal_path` points to an actually paired image, not a randomly matched image. Thermal features are grayscale intensity descriptors, not physical temperatures unless calibrated. For independent thermal images, use `python thermal_only.py thermal_manifest.csv` with columns path,group,label; this is an independent RF baseline, not a temporal XLightDetect experiment.

```bash
python run_pipeline.py --profile colab --dataset motor_ac --manifest data/ac/manifest.csv --suite
python run_pipeline.py --profile colab --dataset motor_ac --manifest data/ac/manifest.csv --target-manifest data/dc/manifest.csv
```

Cross-device testing requires common channels, comparable acquisition conditions and shared labels. MATLAB/Simulink CSV exports can be consumed through the same manifest adapter. No Simulink model or physical HIL environment is provided.

## Method

Savitzky–Golay smoothing, amplitude-preserving statistics, normalized FFT, orthogonal Haar DWT and an iterative variational narrow-band decomposition (VMD-style, zero dual-ascent variant) create chronological window feature sequences. Training-only standardization avoids leakage. XLightDetect uses two Conv1D blocks, pooling, bidirectional LSTM, additive attention and a dense classifier. IGWO uses logistic initialization, leader updates and decaying chaotic perturbation. Fitness combines validation cross-entropy (0.8) and measured inference milliseconds / 15 (0.2); this is not a hard deadline guarantee. Class imbalance is handled with weighted cross-entropy rather than synthetic oversampling. Architectural ablations use fixed configurations; optimizer comparisons have matched candidate budgets. Attention is descriptive, not causal.

## Deployment

```bash
pip install -r requirements-edge.txt
python deploy.py export --run outputs/42
python deploy.py benchmark --run outputs/42 --runtime onnx
python deploy.py stream --run outputs/42 --manifest data/ac/manifest.csv
```

ONNX is exported at batch size one; export checks numerical agreement. Edge dependency versions may need adaptation for Raspberry Pi/Jetson. The included benchmark measures inference on the executing device, not a proxy for physical edge hardware. Streaming is offline replay with simulated advisory events, not a hardware control loop. Never use the model as the sole safety protection. Load only trusted checkpoints and joblib files.

## Outputs

Per seed: split identifiers, model checkpoint, scaler, candidate trace, learning curves, predictions, attention, confusion matrix, ROC/PR curves, EDA (including PCA of predicted probabilities), runtime metadata, metrics CSV. Plots are PNG (600 dpi) and PDF. The suite adds comparator metrics and noise results. Multi-seed runs produce summary and paired Wilcoxon/Holm tests with difference confidence intervals.

## Verification and scope

Four core unit tests and the synthetic smoke pipeline, CPU benchmark and replay were executed in the build environment. The included synthetic outputs are software checks, not manuscript results. ONNX dependencies were absent in the build environment; export and physical edge deployment were not tested. Full suite, research-scale search, actual data, TFLite, hardware-in-loop, cross-load/speed holdout, PCA feature compaction, augmentation, attention masking, and all originally proposed publication figures are not fully validated or implemented. See source for exact supported scope. The manuscript's reported 94.2% accuracy, 93.9% macro F1 and sub-15 ms edge latency are not independently reproduced.
