import torch
import numpy as np
import json

from pathlib import Path
from sklearn.datasets import fetch_lfw_people
from model import ImprovedNet

base = Path(__file__).resolve().parent.parent

model = ImprovedNet()

model.load_state_dict(torch.load(
    base / 'models/face_model.pth',
    map_location='cpu',
    weights_only=True
))

model.eval()

with open(base / 'results/test_results.json') as f:
    threshold = json.load(f)['identification_threshold']

print("Model Loaded")

lfw = fetch_lfw_people(
    min_faces_per_person=1,
    resize=0.5,
    color=True
)

split = np.load(base / 'models/dataset_split.npz')
test_ids = split['test_ids']

idx = np.where(np.isin(lfw.target, test_ids))[0]

images = lfw.images[idx]
labels = lfw.target[idx]

embeddings = []

with torch.no_grad():
    for i in range(0, len(images), 32):

        batch = torch.tensor(images[i:i+32])
        batch = batch.permute(0, 3, 1, 2)

        embeddings.append(model(batch).numpy())

embeddings = np.vstack(embeddings)

rng = np.random.default_rng(42)
ids = rng.permutation(test_ids)

known_ids = ids[:int(len(ids) * 0.8)]

gallery = []
queries = []

for person in known_ids:

    indices = np.where(labels == person)[0]
    indices = rng.permutation(indices)

    queries.append((indices[0], person))

    centroid = embeddings[indices[1:]].mean(axis=0)
    centroid /= max(np.linalg.norm(centroid), 1e-12)

    gallery.append(centroid)

gallery = np.array(gallery)

top1 = 0
top5 = 0
rejected_correct = 0
correct_distances = []
wrong_distances = []

for index, person in queries:

    distances = np.linalg.norm(
        gallery - embeddings[index], axis=1
    )

    order = np.argsort(distances)
    nearest = known_ids[order[0]]

    if nearest == person:
        top1 += 1
        correct_distances.append(distances[order[0]])

        if distances[order[0]] > threshold:
            rejected_correct += 1

    else:
        wrong_distances.append(distances[order[0]])

    if person in known_ids[order[:5]]:
        top5 += 1

total = len(queries)

print("\nDiagnostic Results")
print("Total Known Persons:", total)
print("Top-1 Accuracy:", round(top1 / total * 100, 2), "%")
print("Top-5 Accuracy:", round(top5 / total * 100, 2), "%")
print("Correct Matches:", top1)
print("Wrong Matches:", total - top1)
print("Correct Matches Rejected:", rejected_correct)

if correct_distances:
    print("Average Correct Distance:",
          round(float(np.mean(correct_distances)), 4))

if wrong_distances:
    print("Average Wrong Distance:",
          round(float(np.mean(wrong_distances)), 4))