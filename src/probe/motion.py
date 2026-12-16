"""Frozen MotionBERT-Lite features from one audited camera per squat."""

import zipfile
from collections import defaultdict

import numpy as np

from src import ValidationError
from src.data import PUBLIC_DIR, require_file, sha256_file
from src.features import _load_audit, _released_pixels, row_key, score_rep, valid_mask

CHECKPOINT = PUBLIC_DIR.parent / "motionbert" / "latest_epoch.bin"
CHECKPOINT_SHA = "6a6ad0055c7ad50da083af0549a24c52ec1c21f89e440912645054d74be0a461"


def load_encoder():
    if sha256_file(require_file(CHECKPOINT)) != CHECKPOINT_SHA:
        raise ValidationError(f"{CHECKPOINT}: unexpected MotionBERT-Lite checksum")
    import torch
    from lib.model.DSTformer import DSTformer

    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["model_pos"]
    torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(state, "module.")
    model = DSTformer()
    model.load_state_dict(state)
    return model.eval().requires_grad_(False)


def h36m(span):
    """Map pixel x, y and visibility to the encoder's 17 joints and square crop."""
    if not 1 <= len(span) <= 243:
        raise ValidationError("MotionBERT needs 1–243 valid frames")
    x = span[:, :, [0, 1, 3]].astype(np.float32)
    y = x[:, [23, 24, 26, 28, 23, 25, 27, 11, 11, 0, 7, 11, 13, 15, 12, 14, 16]]
    y[:, 0] = x[:, [23, 24]].mean(axis=1)
    y[:, 8] = x[:, [11, 12]].mean(axis=1)
    y[:, 7] = y[:, [0, 8]].mean(axis=1)
    y[:, 10] = x[:, [7, 8]].mean(axis=1)
    y[~np.isfinite(y).all(axis=2)] = 0
    visible = y[:, :, 2] > 0
    xy = y[visible, :2]
    if not len(xy) or np.ptp(xy, axis=0).max() == 0:
        raise ValidationError("MotionBERT needs a visible, nondegenerate pose")
    y[visible, :2] = (2 * xy - xy.min(axis=0) - xy.max(axis=0)) / np.ptp(xy, axis=0).max()
    y[~visible] = 0
    return y


def embed(model, span, bottom):
    """Pool lower-body tokens across the valid movement and near its bottom."""
    import torch

    valid = valid_mask(span)
    frames = np.flatnonzero(valid)
    if bottom not in frames:
        raise ValidationError("missing valid bottom frame")
    with torch.inference_mode():
        tokens = model.get_representation(torch.from_numpy(h36m(span[valid]))[None])
        legs = tokens[0, :, :7].mean(dim=1).numpy()
    vector = np.concatenate([legs.mean(axis=0), legs[abs(frames - bottom) <= 2].mean(axis=0)])
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm == 0:
        raise ValidationError("invalid MotionBERT embedding")
    return vector / norm


def public_embeddings(rows):
    audit = _load_audit()
    if audit["pose_source"] != "released":
        raise ValidationError("probe requires public features from --pose-source released")
    streams = {(g["video_id"], g["orientation_deg"], g["camera_id"]): g["stream"]
               for g in audit["groups"]}
    groups = defaultdict(list)
    for row in rows:
        if row["feature_status"] == "ok":
            groups[streams[row["recording_id"], row["orientation_deg"], row["camera_id"]]].append(row)

    model = load_encoder()
    vectors = {}
    archive = require_file(PUBLIC_DIR / "jointSequences-mediapipe.zip")
    with zipfile.ZipFile(archive) as poses:
        for stream, group in sorted(groups.items()):
            pixels = _released_pixels(poses, audit["streams"][stream])
            for row in group:
                start, end = row["start_frame"], row["end_frame"]
                score = score_rep(pixels, start, end, row["fps"])
                if score["feature_status"] != "ok":
                    raise ValidationError(f"{row_key(row)}: pose QC differs from feature export")
                bottom = score["roles"]["bottom"] - start
                vectors[row_key(row)] = embed(model, pixels[start:end + 1], bottom)
    return vectors
