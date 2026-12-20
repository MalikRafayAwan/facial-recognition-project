import json
import torch
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.datasets import fetch_lfw_people
from sklearn.metrics import accuracy_score, roc_curve, roc_auc_score
from sklearn.decomposition import PCA
from model import ImprovedNet


# Load model
base = Path(__file__).resolve().parent.parent
results = base / 'results'
results.mkdir(exist_ok=True)

with open(base / 'models/config.json') as f:
    config = json.load(f)

threshold = config['threshold']

model = ImprovedNet()

weights = torch.load(
    base / 'models/face_model.pth',
    map_location='cpu',
    weights_only=True
)

model.load_state_dict(weights)
model.eval()

print("Model loaded successfully")
print("Embedding Size:", config['embedding_size'])

with torch.no_grad():
    sample = torch.zeros(1, 3, 62, 47)
    output = model(sample)

print("Output Shape:", output.shape)


# Load dataset
print("\nLoading LFW Dataset...")

lfw = fetch_lfw_people(
    min_faces_per_person=1,
    resize=0.5,
    color=True
)

images = lfw.images
labels = lfw.target
names = lfw.target_names

with np.load(base / 'models/dataset_split.npz') as split:
    train_ids = split['train_ids']
    val_ids = split['val_ids']
    test_ids = split['test_ids']

overlap = set(test_ids) & (set(train_ids) | set(val_ids))

if overlap:
    raise ValueError("Identity overlap detected")

test_idx = np.where(np.isin(labels, test_ids))[0]
val_idx = np.where(np.isin(labels, val_ids))[0]

test_images = images[test_idx]
test_labels = labels[test_idx]

val_images = images[val_idx]
val_labels = labels[val_idx]

print("Testing People:", len(test_ids))
print("Testing Images:", len(test_images))
print("Identity Overlap:", len(overlap))


# Generate embeddings
def get_embeddings(data):

    vectors = []

    with torch.no_grad():

        for i in range(0, len(data), 32):

            batch = torch.tensor(data[i:i+32])
            batch = batch.permute(0, 3, 1, 2)

            output = model(batch)
            vectors.append(output.numpy())

    return np.vstack(vectors)


embeddings = get_embeddings(test_images)
val_embeddings = get_embeddings(val_images)

print("Embeddings Shape:", embeddings.shape)


# Face verification
rng = np.random.default_rng(42)

positive_dist = []
negative_dist = []

for person in test_ids:

    same = np.where(test_labels == person)[0]
    different = np.where(test_labels != person)[0]

    a, p = rng.choice(same, 2, replace=False)
    n = rng.choice(different)

    pos = np.linalg.norm(embeddings[a] - embeddings[p])
    neg = np.linalg.norm(embeddings[a] - embeddings[n])

    positive_dist.append(pos)
    negative_dist.append(neg)

distances = np.array(positive_dist + negative_dist)

actual = [1] * len(positive_dist) + [0] * len(negative_dist)

predicted = (distances <= threshold).astype(int)

accuracy = accuracy_score(actual, predicted)
auc_score = roc_auc_score(actual, -distances)

print("\nVerification Results")
print("Total Pairs:", len(actual))
print("Threshold:", round(threshold, 5))
print("Accuracy:", round(accuracy * 100, 2), "%")
print("AUC:", round(auc_score, 4))


# ROC Curve
fpr, tpr, _ = roc_curve(actual, -distances)

plt.figure(figsize=(7, 5))

plt.plot(fpr, tpr, label=f'AUC = {auc_score:.4f}')
plt.plot([0, 1], [0, 1], 'k--')

plt.title('Test ROC Curve')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(results / 'roc_curve.png', dpi=200)
plt.close()


# Distance histogram
plt.figure(figsize=(8, 5))

bins = np.linspace(distances.min(), distances.max(), 31)

plt.hist(positive_dist, bins=bins, alpha=0.6,
         color='green', label='Same Person')

plt.hist(negative_dist, bins=bins, alpha=0.6,
         color='red', label='Different Person')

plt.axvline(threshold, color='black',
            linestyle='--', label='Threshold')

plt.title('Distance Distribution')
plt.xlabel('Euclidean Distance')
plt.ylabel('Frequency')
plt.legend()
plt.tight_layout()

plt.savefig(results / 'distance_histogram.png', dpi=200)
plt.close()


# Create gallery
def create_gallery(ids, labels, embeddings):

    rng = np.random.default_rng(42)
    ids = rng.permutation(ids)

    split_point = int(len(ids) * 0.8)

    known_ids = ids[:split_point]
    unknown_ids = ids[split_point:]

    gallery = {}
    queries = []

    for person in known_ids:

        idx = np.where(labels == person)[0]
        idx = rng.permutation(idx)

        queries.append((idx[0], person))

        centroid = embeddings[idx[1:]].mean(axis=0)
        centroid = centroid / max(np.linalg.norm(centroid), 1e-12)

        gallery[person] = centroid

    for person in unknown_ids:

        idx = np.where(labels == person)[0]
        queries.append((rng.choice(idx), -1))

    return gallery, queries


gallery, queries = create_gallery(
    test_ids, test_labels, embeddings
)

val_gallery, val_queries = create_gallery(
    val_ids, val_labels, val_embeddings
)

print("\nGallery Results")
print("Known People:", len(gallery))
print("Unknown People:", len(queries) - len(gallery))
print("Total Queries:", len(queries))


# Face identification
def identify_face(embedding, gallery, threshold):

    best_distance = float('inf')
    best_id = -1

    for person, centroid in gallery.items():

        distance = np.linalg.norm(embedding - centroid)

        if distance < best_distance:
            best_distance = distance
            best_id = person

    if best_distance > threshold:
        return -1, best_distance

    return best_id, best_distance


# Identification threshold calibration
val_distances = []
val_actual = []
val_predicted = []

for index, actual_id in val_queries:

    predicted_id, distance = identify_face(
        val_embeddings[index], val_gallery, float('inf')
    )

    val_distances.append(distance)
    val_actual.append(actual_id)
    val_predicted.append(predicted_id)

val_distances = np.array(val_distances)
val_actual = np.array(val_actual)
val_predicted = np.array(val_predicted)

best_score = -1
identification_threshold = 0.0

known = val_actual != -1
unknown = val_actual == -1

for t in np.unique(np.append(val_distances, 0.0)):

    pred = np.where(
        val_distances <= t, val_predicted, -1
    )

    known_acc = np.mean(pred[known] == val_actual[known])
    unknown_acc = np.mean(pred[unknown] == -1)

    score = (known_acc + unknown_acc) / 2

    if score > best_score:
        best_score = score
        identification_threshold = float(t)

print("\nIdentification Threshold:",
      round(identification_threshold, 5))


# Test identification
correct = 0
known_correct = 0
unknown_correct = 0

identification_results = []

for index, actual_id in queries:

    predicted_id, distance = identify_face(
        embeddings[index], gallery, identification_threshold
    )

    actual_name = names[actual_id] if actual_id != -1 else "Unknown"
    predicted_name = names[predicted_id] if predicted_id != -1 else "Unknown"

    if actual_id == predicted_id:

        correct += 1

        if actual_id == -1:
            unknown_correct += 1
        else:
            known_correct += 1

    identification_results.append(
        (index, actual_name, predicted_name, distance)
    )

identification_acc = correct / len(queries) * 100
known_accuracy = known_correct / len(gallery) * 100

unknown_total = len(queries) - len(gallery)
unknown_accuracy = unknown_correct / unknown_total * 100

print("\nIdentification Results")
print("Correct Predictions:", correct)
print("Wrong Predictions:", len(queries) - correct)
print("Identification Accuracy:", round(identification_acc, 2), "%")
print("Known Accuracy:", round(known_accuracy, 2), "%")
print("Unknown Detection:", round(unknown_accuracy, 2), "%")


# PCA visualization
unique_ids, counts = np.unique(test_labels, return_counts=True)

top_ids = unique_ids[np.argsort(counts)[-10:]]

mask = np.isin(test_labels, top_ids)

pca = PCA(n_components=2, random_state=42)

points = pca.fit_transform(embeddings[mask])
selected_labels = test_labels[mask]

plt.figure(figsize=(10, 7))

for person in top_ids:

    idx = selected_labels == person

    plt.scatter(
        points[idx, 0],
        points[idx, 1],
        label=names[person],
        alpha=0.7,
        s=20
    )

plt.title('PCA Visualization of Face Embeddings')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.legend(fontsize=8)
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(results / 'pca_embeddings.png', dpi=200)
plt.close()


# Correct and wrong predictions
correct_examples = []
wrong_examples = []

for item in identification_results:

    index, actual_name, predicted_name, distance = item

    if actual_name == predicted_name:
        correct_examples.append(item)
    else:
        wrong_examples.append(item)


def show_examples(data, title, filename):

    if not data:
        print("No examples available:", title)
        return

    plt.figure(figsize=(12, 7))

    for i, item in enumerate(data[:6]):

        index, actual_name, predicted_name, distance = item

        plt.subplot(2, 3, i + 1)
        plt.imshow(test_images[index])

        plt.title(
            f'Actual: {actual_name}\n'
            f'Predicted: {predicted_name}\n'
            f'Distance: {distance:.3f}',
            fontsize=9
        )

        plt.axis('off')

    plt.suptitle(title)
    plt.tight_layout()

    plt.savefig(results / filename, dpi=200)
    plt.close()


show_examples(
    correct_examples,
    'Correct Predictions',
    'correct_predictions.png'
)

show_examples(
    wrong_examples,
    'Wrong Predictions',
    'wrong_predictions.png'
)


# Save testing results
metrics = {
    'verification_accuracy': round(float(accuracy) * 100, 2),
    'auc': round(float(auc_score), 4),
    'verification_threshold': threshold,
    'identification_threshold': identification_threshold,
    'identification_accuracy': round(identification_acc, 2),
    'known_accuracy': round(known_accuracy, 2),
    'unknown_detection': round(unknown_accuracy, 2)
}

with open(results / 'test_results.json', 'w') as f:
    json.dump(metrics, f, indent=4)

print("\nAll results and graphs saved successfully")