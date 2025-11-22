import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score

IMG_SIZE = (64, 64)

MAX_PER_CLASS = 2000   # مثلاً استخدم 2000 صورة open و 2000 closed


def load_images_from_folder(folder, label, max_images=None):
    images = []
    labels = []

    files = [
        f for f in os.listdir(folder)
        if os.path.isfile(os.path.join(folder, f))
    ]

    files.sort()

    if max_images is not None:
        files = files[:max_images]

    for filename in files:
        file_path = os.path.join(folder, filename)

        img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        img = cv2.resize(img, IMG_SIZE)

        img_flat = img.flatten()

        images.append(img_flat)
        labels.append(label)

    return images, labels


def main():
    base_dir = os.path.join(os.path.dirname(__file__), "data")
    open_dir = os.path.join(base_dir, "open")
    closed_dir = os.path.join(base_dir, "closed")

    X = []
    y = []

    open_images, open_labels = load_images_from_folder(
        open_dir, 0, max_images=MAX_PER_CLASS
    )
    closed_images, closed_labels = load_images_from_folder(
        closed_dir, 1, max_images=MAX_PER_CLASS
    )

    X.extend(open_images)
    X.extend(closed_images)
    y.extend(open_labels)
    y.extend(closed_labels)

    X = np.array(X)
    y = np.array(y)

    print(f"عدد الصور الكلي: {len(X)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = SVC(kernel="linear", probability=True)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.2f}")

    labels = [0, 1]
    target_names = ["Open", "Closed"]
    print(
        classification_report(
            y_test,
            y_pred,
            labels=labels,
            target_names=target_names,
            zero_division=0,
        )
    )

    if len(X_test) > 0:
        sample = X_test[0].reshape(1, -1)
        proba = model.predict_proba(sample)[0]
        pred = np.argmax(proba)

        label_str = "Open" if pred == 0 else "Closed"
        print(f"تنبؤ على عينة واحدة: {label_str}")
        print(f"Closed: {proba[1]:.2f} | Open: {proba[0]:.2f}")


if __name__ == "__main__":
    main()
