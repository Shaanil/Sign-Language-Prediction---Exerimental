import os, glob
from collections import Counter

ROOT = r"Dataset - MP - CSV"  # <-- change if needed

csv_files = glob.glob(os.path.join(ROOT, "**", "*.csv"), recursive=True)
labels = [os.path.basename(os.path.dirname(f)) for f in csv_files]
counts = Counter(labels)

print("Total classes:", len(counts))
print("Total files:", len(csv_files))

# show top 20 biggest classes
print("\nTop 20 classes:")
for k, v in counts.most_common(20):
    print(f"{k:30s} {v}")

# show how many classes are tiny
for n in [1,2,3,5,10,20,50]:
    small = sum(1 for c in counts.values() if c <= n)
    print(f"Classes with <= {n} files: {small}")