import os, glob, ast, re
import numpy as np
import pandas as pd
import joblib
from collections import Counter, defaultdict

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, accuracy_score

# ======= CHANGE THIS =======
ROOT = r"Dataset - MP - CSV"   # folder that contains class folders
MIN_FILES_PER_CLASS = 20             # try 20 first (≈71 classes). later try 10 (≈116 classes)
MAX_FILES_PER_CLASS = 60             # cap big classes so they don't dominate
# ===========================

def parse_cell(s):
    if pd.isna(s): return [0.0, 0.0, 0.0, 0.0]
    try:
        v = ast.literal_eval(str(s))
        if isinstance(v, (list, tuple)) and len(v) >= 3:
            if len(v) == 3: v = list(v) + [1.0]
            return [float(v[0]), float(v[1]), float(v[2]), float(v[3])]
    except Exception:
        pass
    nums = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", str(s))
    nums = [float(x) for x in nums[:4]]
    while len(nums) < 4: nums.append(0.0)
    return nums

def load_pose_csv(csv_path):
    raw = pd.read_csv(csv_path, header=None)
    T, L = raw.shape
    seq = np.array([[parse_cell(raw.iat[i, j]) for j in range(L)] for i in range(T)], dtype=np.float32)
    return seq  # (T,33,4)

# MediaPipe Pose indices: L/R shoulder=11/12, L/R hip=23/24
def normalize_pose(seq):
    xyz = seq[..., :3]
    vis = seq[..., 3:4]

    root = (xyz[:, 23, :] + xyz[:, 24, :]) / 2.0
    xyz = xyz - root[:, None, :]

    scale = np.linalg.norm(xyz[:, 11, :] - xyz[:, 12, :], axis=1)
    scale = np.where(scale < 1e-6, 1.0, scale)
    xyz = xyz / scale[:, None, None]

    return np.concatenate([xyz, vis], axis=2)

def featurize_clip(seq):
    seq = normalize_pose(seq)   # (T,33,4)
    xyz = seq[..., :3]
    vis = seq[..., 3]

    pos_mean = xyz.mean(axis=0).reshape(-1)
    pos_std  = xyz.std(axis=0).reshape(-1)
    vis_mean = vis.mean(axis=0).reshape(-1)
    vis_std  = vis.std(axis=0).reshape(-1)

    if xyz.shape[0] < 3:
        speed = np.zeros((1, xyz.shape[1]), dtype=xyz.dtype)
    else:
        dxyz = np.diff(xyz, axis=0)
        speed = np.linalg.norm(dxyz, axis=2)

    speed_mean = speed.mean(axis=0).reshape(-1)
    speed_std  = speed.std(axis=0).reshape(-1)

    return np.concatenate([pos_mean, pos_std, vis_mean, vis_std, speed_mean, speed_std], axis=0)


# 1) Find all CSV files
csv_files = glob.glob(os.path.join(ROOT, "**", "*.csv"), recursive=True)
if not csv_files:
    raise ValueError(f"No CSV files found under: {ROOT}")

labels = [os.path.basename(os.path.dirname(f)) for f in csv_files]
counts = Counter(labels)

# 2) Keep only classes with enough files
allowed = {c for c, n in counts.items() if n >= MIN_FILES_PER_CLASS}

# 3) Cap max files per class (downsample)
by_class = defaultdict(list)
for f in csv_files:
    c = os.path.basename(os.path.dirname(f))
    if c in allowed:
        by_class[c].append(f)

kept_files = []
for c, files in by_class.items():
    files = sorted(files)  # deterministic
    kept_files.extend(files[:MAX_FILES_PER_CLASS])

print("Total files found:", len(csv_files))
print("Classes total:", len(counts))
print(f"Classes kept (>= {MIN_FILES_PER_CLASS} files):", len(allowed))
print("Files used after capping:", len(kept_files))

# 4) Build X, y
X_list, y_list = [], []
for f in kept_files:
    c = os.path.basename(os.path.dirname(f))
    seq = load_pose_csv(f)
    if seq.shape[1] != 33:
        continue
    X_list.append(featurize_clip(seq))
    y_list.append(c)

X = np.vstack(X_list)
y = np.array(y_list)

print("\nClass counts used (after capping), top 20:")
for k, v in Counter(y).most_common(20):
    print(f"{k:30s} {v}")

# 5) Encode labels and split
le = LabelEncoder()
y_enc = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

# 6) Train (good for many classes)
model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(
        max_iter=5000,
        n_jobs=-1,
        class_weight="balanced",
        C=0.5
    ))
])

model.fit(X_train, y_train)

# 7) Evaluate (Top-1, Top-5, Macro-F1)
proba = model.predict_proba(X_test)
pred = np.argmax(proba, axis=1)

acc = accuracy_score(y_test, pred)
macro_f1 = f1_score(y_test, pred, average="macro")

top5 = np.argsort(proba, axis=1)[:, -5:]
top5_acc = np.mean([y_test[i] in top5[i] for i in range(len(y_test))])

print("\nTop-1 Accuracy:", acc)
print("Top-5 Accuracy:", top5_acc)
print("Macro F1:", macro_f1)
print("\nReport:\n", classification_report(y_test, pred, target_names=le.classes_))

# 8) Save
joblib.dump(model, "pose_model_head.joblib")
joblib.dump(le, "label_encoder_head.joblib")
print("\nSaved: pose_model_head.joblib and label_encoder_head.joblib")