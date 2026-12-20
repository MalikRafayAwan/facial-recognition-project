"""Run from the project folder with python scripts/test_v3.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.datasets import fetch_lfw_people
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve

from model_v3 import load_model

base = Path(__file__).resolve().parent.parent
folder = base / 'models' / 'v3'
results = base / 'results' / 'v3'


def load_test_ids():
    with np.load(folder / 'dataset_split.npz') as split:
        train, val, test = (split[key] for key in ['train_ids', 'val_ids', 'test_ids'])

    if set(test) & (set(train) | set(val)) or set(train) & set(val):
        raise ValueError('An identity occurs in more than one split.')

    # Use the same identity order as V2 for reproducible pair sampling.
    old_split = base / 'models' / 'dataset_split.npz'
    if old_split.exists():
        with np.load(old_split) as old:
            if set(old['test_ids']) != set(test):
                raise ValueError('V2 and V3 use different test identities. Check both splits.')
            test = old['test_ids']
        print('V2 and V3 test identities match.')
    return test


@torch.no_grad()
def get_embeddings(model, images):
    batches = []
    for start in range(0, len(images), 32):
        batch = torch.tensor(images[start:start+32], dtype=torch.float32)
        batches.append(model(batch.permute(0, 3, 1, 2)).numpy())
    return np.vstack(batches)


def verify(vectors, labels, test_ids, threshold):
    rng = np.random.default_rng(42)
    positive, negative = [], []
    for person in test_ids:
        same = np.flatnonzero(labels == person)
        different = np.flatnonzero(labels != person)
        a, p = rng.choice(same, 2, replace=False)
        n = rng.choice(different)
        positive.append(np.linalg.norm(vectors[a] - vectors[p]))
        negative.append(np.linalg.norm(vectors[a] - vectors[n]))

    distances = np.array(positive + negative)
    actual = [1] * len(positive) + [0] * len(negative)
    accuracy = accuracy_score(actual, distances <= threshold)
    auc = roc_auc_score(actual, -distances)
    fpr, tpr, _ = roc_curve(actual, -distances)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f'AUC = {auc:.4f}')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False positive rate')
    plt.ylabel('True positive rate')
    plt.title('V3 test ROC curve')
    plt.legend()
    save_plot('roc_curve.png')

    plt.figure(figsize=(8, 5))
    bins = np.histogram_bin_edges(distances, bins=30)
    plt.hist(positive, bins, alpha=0.65, label='Same person')
    plt.hist(negative, bins, alpha=0.65, label='Different people')
    plt.axvline(threshold, color='black', linestyle='--', label='Validation threshold')
    plt.title('V3 test pairs')
    plt.xlabel('Euclidean distance')
    plt.ylabel('Number of pairs')
    plt.legend()
    save_plot('distance_histogram.png')

    return {'pairs': len(actual), 'verification_accuracy_pct': round(float(accuracy)*100, 2),
            'auc': round(float(auc), 4), 'verification_threshold': threshold}


def identify(vectors, labels, test_ids, threshold):
    rng = np.random.default_rng(42)
    ids = rng.permutation(test_ids)
    cut = int(0.8 * len(ids))
    known_ids = ids[:cut]
    gallery, queries = [], []

    # Keep one image per enrolled identity out of its gallery centroid.
    for person in known_ids:
        indices = rng.permutation(np.flatnonzero(labels == person))
        queries.append(indices[0])
        centroid = vectors[indices[1:]].mean(axis=0)
        gallery.append(centroid / max(np.linalg.norm(centroid), 1e-12))

    for person in ids[cut:]:
        queries.append(rng.choice(np.flatnonzero(labels == person)))

    gallery = np.array(gallery)
    queries = np.array(queries)
    actual = np.full(len(ids), -1, dtype=int)
    actual[:cut] = known_ids
    predicted = []
    nearest = []

    for idx in queries:
        distances = np.linalg.norm(gallery - vectors[idx], axis=1)
        best = np.argmin(distances)
        nearest.append(known_ids[best])
        predicted.append(known_ids[best] if distances[best] <= threshold else -1)

    predicted = np.array(predicted)
    correct = actual == predicted
    known_acc = correct[:cut].mean()
    unknown_acc = correct[cut:].mean()
    top1 = (np.array(nearest[:cut]) == known_ids).mean()

    metrics = {
        'identification_threshold': threshold, 'known_people': cut,
        'unknown_people': len(ids) - cut, 'top1_before_rejection_pct': round(float(top1)*100, 2),
        'known_correct': int(correct[:cut].sum()),
        'known_rejected': int((predicted[:cut] == -1).sum()),
        'unknown_falsely_accepted': int((predicted[cut:] != -1).sum()),
        'known_accuracy_pct': round(float(known_acc)*100, 2),
        'unknown_detection_pct': round(float(unknown_acc)*100, 2),
        'balanced_accuracy_pct': round(float(known_acc + unknown_acc)*50, 2),
        'identification_accuracy_pct': round(float(correct.mean())*100, 2)
    }
    return metrics, queries, actual, predicted


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(results / filename, dpi=160, bbox_inches='tight')
    plt.close()


def show_examples(images, names, queries, actual, predicted):
    def display_name(person):
        return 'Unknown' if person == -1 else names[person].replace('_', ' ')

    for correct, title in [(True, 'Correct'), (False, 'Wrong')]:
        indices = np.flatnonzero((actual == predicted) == correct)
        plt.figure(figsize=(12, 7))
        plt.suptitle(f'{title} predictions')
        if not len(indices):
            plt.text(0.5, 0.5, 'No examples', ha='center')
            plt.axis('off')
        else:
            for j, i in enumerate(indices[np.linspace(0, len(indices)-1, min(6, len(indices)), dtype=int)]):
                plt.subplot(2, 3, j + 1)
                plt.imshow(images[queries[i]])
                plt.title(f'Actual: {display_name(actual[i])}\nPredicted: {display_name(predicted[i])}', fontsize=9)
                plt.axis('off')
        save_plot(title.lower() + '_predictions.png')


def plot_embeddings(vectors, labels, names):
    people, counts = np.unique(labels, return_counts=True)
    top = people[np.argsort(counts)[-10:]]
    mask = np.isin(labels, top)
    points = PCA(n_components=2, random_state=42).fit_transform(vectors[mask])
    plt.figure(figsize=(10, 6))
    for person in top:
        local = labels[mask] == person
        plt.scatter(points[local, 0], points[local, 1], s=15, alpha=0.65, label=names[person])
    plt.title('V3 embeddings for the ten most photographed test identities')
    plt.xlabel('Principal component 1')
    plt.ylabel('Principal component 2')
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=8)
    save_plot('pca_embeddings.png')


def main():
    required = ['model_v3.pth', 'config_v3.json', 'dataset_split.npz']
    missing = [name for name in required if not (folder / name).is_file()]
    if missing:
        raise SystemExit(f'Copy these files from Final_V3.zip into {folder}: ' + ', '.join(missing))

    results.mkdir(parents=True, exist_ok=True)
    model, config = load_model(folder)
    test_ids = load_test_ids()
    print('Loaded V3. Loading LFW...')
    lfw = fetch_lfw_people(min_faces_per_person=1, resize=0.5, color=True)
    mask = np.isin(lfw.target, test_ids)
    images, labels = lfw.images[mask], lfw.target[mask]
    if any(np.sum(labels == person) < 2 for person in test_ids):
        raise ValueError('Each test identity needs at least two photos.')
    print('Test people:', len(test_ids), '| Test images:', len(images))
    vectors = get_embeddings(model, images)
    metrics = verify(vectors, labels, test_ids, config['threshold'])
    identification, queries, actual, predicted = identify(
        vectors, labels, test_ids, config['identification_threshold']
    )
    metrics.update(identification)
    show_examples(images, lfw.target_names, queries, actual, predicted)
    plot_embeddings(vectors, labels, lfw.target_names)
    with open(results / 'test_results.json', 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=4)
    print('\nV3 Test Results')
    for key, value in metrics.items():
        print(key, '=', value)
    print('Saved results in', results)


if __name__ == '__main__':
    main()
