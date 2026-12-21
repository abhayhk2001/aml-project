# Single-camera squat probes

**Preferred model** — MotionBERT-Lite with separate shallow and inward-knee classifiers. **Backup** — TabPFN on the existing 18 measurements if transfer learning proves impractical. TabPFN is a recorded option only. This experiment uses one previously selected view of each repetition.

## Run the experiment

Use the [project environment and public files](../README.md#setup). The public audit must use the released pose arrays. If the audit and public features already match, skip the first two commands.

```sh
python -m src check-public --view 35 --pose-source released
python -m src features --split public
python -m pip install torch==2.8.0
```

From the project root, fetch the two [MotionBERT source files](https://github.com/Walter0807/MotionBERT/tree/705d3a95354db8bdb696b3492e47a3b5537174ff/lib/model) and [Lite weights](https://huggingface.co/walterzhu/MotionBERT/tree/main/checkpoint/pretrain/MB_lite) once. The probe verifies the checkpoint SHA-256 before loading it with PyTorch's weights-only loader.

```sh
mb=data/public/motionbert
mkdir -p "$mb/lib/model"
for file in lib/model/DSTformer.py lib/model/drop.py LICENSE; do
  curl -fLsS "https://raw.githubusercontent.com/Walter0807/MotionBERT/705d3a95354db8bdb696b3492e47a3b5537174ff/$file" -o "$mb/$file"
done
curl -fLsS https://huggingface.co/walterzhu/MotionBERT/resolve/main/checkpoint/pretrain/MB_lite/latest_epoch.bin -o "$mb/latest_epoch.bin"
```

Run locally with the project virtual environment active.

```sh
PYTHONPATH=data/public/motionbert OMP_NUM_THREADS=4 python -m src.probe
```

Each run replaces only the experimental files in `results/public/probe/`. The `cv.json` file records held-out predictions, separate fault scores and per-person balanced accuracy. The `bundle.pkl` file contains the two refitted probes, their principal components and correct-movement references. The encoder remains a separate download. Only load pickle files you produced and trust. The original CLI, demo and frozen evaluation use the original models.

## How to read the results

- **single** uses every pose-valid eligible rep, including warm-ups. The current embedding is compared with a reference of correct training movements.
- **matched_single** retrains that model on the subset with three consecutive valid predecessors. Use this as the control for **history**, which trains and scores on the same targets.
- **history** adds cosine similarity between the current rep and the person's recent movement, and between that recent movement and the correct reference. Recent movement is the normalized mean of three embeddings. No prior rep is assumed to be correct. Training draws three other valid reps from the same recording, camera and orientation without using order or labels. At prediction time only the three immediately preceding valid reps qualify. A gap resets history.

The encoder stays frozen. Each accepted rep contributes up to 243 valid frames. We map MediaPipe to the 17-joint H36M layout, approximate the head with the ear midpoint, use visibility as confidence and normalize the crop once per rep. We pool pelvis and leg tokens over the rep and within two frames of the estimated bottom. Concatenation and unit normalization yield 1,024 values.

Each leave-one-person-out fold fits its own 16-component PCA, imputation, scaling and two L2 logistic heads (`C=0.1`). The heads use the components, 18 existing measurements and cosine similarities. The reference averages normalized correct centroids with equal weight per training person. For training examples the reference excludes that person's own centroid. A score of at least 0.5 from either head flags the rep. This is a fixed decision rule. The larger score is not a calibrated probability of any fault.

For inference, `src.probe.motion.embed` takes a loaded encoder, a QC-approved pixel landmark span and its zero-based bottom index within that span. Store each returned vector under `src.features.row_key(row)`. After `attach_history(rows)`, call `src.probe.score(bundle, row, vectors)` for a valid row. It selects the single-rep model during warm-up or after a gap and returns both scores and the combined flag.

## Initial public cross-validation

| Probe | Targets | Mean balanced accuracy | Good reps passed | Shallow reps flagged | Inward reps flagged |
|---|---:|---:|---:|---:|---:|
| Single | 365 | 74.44% | 207/258 | 43/53 | 30/54 |
| Matched single | 194 | 72.50% | 75/100 | 39/47 | 26/47 |
| History | 194 | 71.41% | 76/100 | 38/47 | 24/47 |

Balanced accuracy weights people equally. Counts pool reps across people and use the combined flag, so a flagged rep can have the wrong fault type. On the 194 shared targets, history passed one additional good rep and missed three additional faulty reps. The single-rep probe is the stronger starting point in this run.

## Limitations

The public training source contains five people with predictable fault order. A history model can exploit the sequence even when people are held out. Treat results as exploratory. The public cross-validation numbers cannot be compared directly to the four-person final study. The experiment does not read the pilot, final or web sets.
