import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix


CLASS_NAMES = ["Normal_PCB", "Open_Circuit", "Solder_Bridge"]


def generate_synthetic_pcb_image(defect_type, rng, img_size=128):
    img = np.zeros((img_size, img_size), dtype=np.uint8)
    img[:] = 35

    num_traces = 5
    spacing = img_size // (num_traces + 1)
    trace_thickness = 4

    for idx in range(1, num_traces + 1):
        y = idx * spacing
        cv2.line(img, (12, y), (img_size - 12, y), 210, thickness=trace_thickness)
        cv2.circle(img, (12, y), 5, 240, -1)
        cv2.circle(img, (img_size - 12, y), 5, 240, -1)

    if defect_type == 1:
        target_trace = int(rng.integers(1, num_traces + 1))
        y = target_trace * spacing
        break_x = int(rng.integers(32, img_size - 32))
        gap_width = int(rng.integers(8, 16))
        cv2.rectangle(
            img,
            (break_x - gap_width // 2, y - 5),
            (break_x + gap_width // 2, y + 5),
            35,
            thickness=-1
        )
    elif defect_type == 2:
        t1 = int(rng.integers(1, num_traces))
        t2 = t1 + 1
        y1 = t1 * spacing
        y2 = t2 * spacing
        bridge_x = int(rng.integers(30, img_size - 30))
        cv2.line(img, (bridge_x, y1), (bridge_x + int(rng.integers(-4, 5)), y2), 230, thickness=5)
        cv2.circle(img, (bridge_x, (y1 + y2) // 2), 6, 235, -1)

    noise = rng.normal(0, 6, (img_size, img_size))
    noisy_img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return noisy_img


def extract_cv_features(img):
    blurred = cv2.GaussianBlur(img, (3, 3), 0)
    _, binary = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)

    edges = cv2.Canny(blurred, 50, 150)
    edge_density = np.mean(edges > 0)
    copper_ratio = np.mean(binary > 0)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary)
    valid_components = [s[cv2.CC_STAT_AREA] for s in stats[1:] if s[cv2.CC_STAT_AREA] > 20]
    component_count = len(valid_components)
    max_component_area = max(valid_components) if valid_components else 0
    min_component_area = min(valid_components) if valid_components else 0

    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
    horiz_traces = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horiz_kernel)
    non_horizontal_copper = cv2.subtract(binary, horiz_traces)
    bridge_pixel_ratio = np.mean(non_horizontal_copper > 0)

    moments = cv2.moments(binary)
    hu = cv2.HuMoments(moments).flatten()
    hu_log = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)

    return np.array([
        edge_density,
        copper_ratio,
        component_count,
        max_component_area,
        min_component_area,
        bridge_pixel_ratio,
        hu_log[0],
        hu_log[1]
    ], dtype=np.float64)


def save_sample_grid(images, labels, preds, output_path="pcb_inspection_samples.png"):
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.5))
    axes = axes.flatten()
    for i in range(min(6, len(images))):
        axes[i].imshow(images[i], cmap="gray")
        true_name = CLASS_NAMES[labels[i]]
        pred_name = CLASS_NAMES[preds[i]]
        color = "green" if labels[i] == preds[i] else "red"
        axes[i].set_title(f"True: {true_name}\nPred: {pred_name}", color=color, fontsize=9.5)
        axes[i].axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    print("=== PCB-DefectVision: Automated Optical Inspection (AOI) Classifier ===")
    rng = np.random.default_rng(42)

    print("[1/4] Generating synthetic PCB trace images (Normal, Open Circuit, Solder Bridge)...")
    images = []
    labels = []
    samples_per_class = 200
    for class_id in range(3):
        for _ in range(samples_per_class):
            images.append(generate_synthetic_pcb_image(class_id, rng))
            labels.append(class_id)

    images = np.array(images)
    labels = np.array(labels)

    print("[2/4] Extracting OpenCV morphological & topological features...")
    X = np.array([extract_cv_features(im) for im in images])

    X_train, X_test, y_train, y_test, img_train, img_test = train_test_split(
        X, labels, images, test_size=0.25, random_state=42, stratify=labels
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("[3/4] Training Support Vector Machine (SVM) visual defect classifier...")
    clf = SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42)
    clf.fit(X_train_scaled, y_train)
    y_pred = clf.predict(X_test_scaled)

    print("\n--- Automated Optical Inspection Report ---")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    print("[4/4] Saving visual inspection sample grid to pcb_inspection_samples.png...")
    save_sample_grid(img_test[:6], y_test[:6], y_pred[:6], "pcb_inspection_samples.png")
    print("Done! Optical inspection pipeline completed.")


if __name__ == "__main__":
    main()
