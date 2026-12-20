import torch
import numpy as np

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

print("Model loaded successfully")


# Load validation dataset
lfw = fetch_lfw_people(
    min_faces_per_person=1,
    resize=0.5,
    color=True
)

split = np.load(base / 'models/dataset_split.npz')
val_ids = split['val_ids']

idx = np.where(np.isin(lfw.target, val_ids))[0]

images = lfw.images[idx]
labels = lfw.target[idx]

print("Validation Images:", len(images))
print("Validation People:", len(val_ids))


# Generate embeddings
def get_embeddings(images):

    original = []
    flipped = []

    with torch.no_grad():

        for i in range(0, len(images), 32):

            batch = torch.tensor(images[i:i+32])
            batch = batch.permute(0, 3, 1, 2)

            emb = model(batch)
            flip_emb = model(torch.flip(batch, dims=[3]))

            combined = torch.nn.functional.normalize(
                emb + flip_emb, dim=1
            )

            original.append(emb.numpy())
            flipped.append(combined.numpy())

    return np.vstack(original), np.vstack(flipped)


embeddings, flip_embeddings = get_embeddings(images)

print("Embeddings generated")


# Prepare gallery and queries
rng = np.random.default_rng(42)

ids = rng.permutation(val_ids)
split_point = int(len(ids) * 0.8)

known_ids = ids[:split_point]
unknown_ids = ids[split_point:]

gallery_indices = {}
queries = []

for person in known_ids:

    indices = np.where(labels == person)[0]
    indices = rng.permutation(indices)

    gallery_indices[person] = indices[1:]
    queries.append((indices[0], person))

for person in unknown_ids:

    indices = np.where(labels == person)[0]
    queries.append((rng.choice(indices), -1))


# Compare identification methods
def compare_method(embeddings, method, title):

    gallery = []
    gallery_labels = []

    for person, indices in gallery_indices.items():

        if method == 'centroid':

            centroid = embeddings[indices].mean(axis=0)
            centroid /= max(np.linalg.norm(centroid), 1e-12)

            gallery.append(centroid)
            gallery_labels.append(person)

        else:

            for index in indices:
                gallery.append(embeddings[index])
                gallery_labels.append(person)

    gallery = np.array(gallery)
    gallery_labels = np.array(gallery_labels)

    actual = []
    predicted = []
    distances = []

    for index, person in queries:

        dist = np.linalg.norm(
            gallery - embeddings[index], axis=1
        )

        nearest = np.argmin(dist)

        actual.append(person)
        predicted.append(gallery_labels[nearest])
        distances.append(dist[nearest])

    actual = np.array(actual)
    predicted = np.array(predicted)
    distances = np.array(distances)

    known = actual != -1
    unknown = actual == -1

    top1 = np.mean(predicted[known] == actual[known])

    best_score = -1
    best_threshold = 0

    for t in np.unique(np.append(distances, 0.0)):

        final_pred = np.where(distances <= t, predicted, -1)

        known_acc = np.mean(
            final_pred[known] == actual[known]
        )

        unknown_acc = np.mean(
            final_pred[unknown] == -1
        )

        score = (known_acc + unknown_acc) / 2

        if score > best_score:

            best_score = score
            best_threshold = t
            best_known = known_acc
            best_unknown = unknown_acc

    print("\n", title)
    print("Top-1 Accuracy:", round(top1 * 100, 2), "%")
    print("Best Threshold:", round(float(best_threshold), 5))
    print("Known Accuracy:", round(best_known * 100, 2), "%")
    print("Unknown Detection:", round(best_unknown * 100, 2), "%")
    print("Balanced Accuracy:", round(best_score * 100, 2), "%")

    return best_score


# Run all methods
scores = {}

scores['Centroid'] = compare_method(
    embeddings, 'centroid', 'Nearest Centroid'
)

scores['Neighbour'] = compare_method(
    embeddings, 'neighbour', 'Nearest Neighbour'
)

scores['Centroid + Flip'] = compare_method(
    flip_embeddings, 'centroid', 'Centroid + Flip'
)

scores['Neighbour + Flip'] = compare_method(
    flip_embeddings, 'neighbour', 'Nearest Neighbour + Flip'
)

best_method = max(scores, key=scores.get)

print("\nBest Method:", best_method)
print("Best Balanced Accuracy:",
      round(scores[best_method] * 100, 2), "%")