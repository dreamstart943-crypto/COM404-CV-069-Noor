
import os
import csv
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ==============================
# Project: Horn-Schunck Optical Flow
# Project Code: CV-069
# ==============================

DATASET_DIR = "Middlebury"
OUTPUT_DIR = "results"

ALPHAS = [0.5, 1.0, 2.0, 5.0]
ITERATIONS_LIST = [50, 100, 200]

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------- Read .flo Ground Truth ----------

def read_flo(path):
    with open(path, "rb") as f:
        magic = np.fromfile(f, np.float32, count=1)[0]

        if magic != 202021.25:
            raise ValueError("Invalid .flo file")

        width = np.fromfile(f, np.int32, count=1)[0]
        height = np.fromfile(f, np.int32, count=1)[0]

        data = np.fromfile(f, np.float32, count=2 * width * height)

    return data.reshape((height, width, 2))


# ---------- Find Image Sequences ----------

def find_sequences(root):
    sequences = []

    for folder in Path(root).rglob("*"):
        if not folder.is_dir():
            continue

        im0 = folder / "im0.png"
        im1 = folder / "im1.png"

        gt = None
        for name in ["flow.flo", "gt.flo"]:
            candidate = folder / name
            if candidate.exists():
                gt = candidate
                break

        if im0.exists() and im1.exists() and gt is not None:
            sequences.append((folder.name, im0, im1, gt))

    return sequences


# ---------- Horn-Schunck Algorithm ----------

def horn_schunck(img1, img2, alpha, iterations):

    img1 = img1.astype(np.float32) / 255.0
    img2 = img2.astype(np.float32) / 255.0

    kernel_x = np.array([
        [-1, 1],
        [-1, 1]
    ], dtype=np.float32) / 4.0

    kernel_y = np.array([
        [-1, -1],
        [1, 1]
    ], dtype=np.float32) / 4.0

    kernel_t = np.ones((2, 2), dtype=np.float32) / 4.0

    ix = (
        cv2.filter2D(img1, -1, kernel_x) +
        cv2.filter2D(img2, -1, kernel_x)
    ) / 2.0

    iy = (
        cv2.filter2D(img1, -1, kernel_y) +
        cv2.filter2D(img2, -1, kernel_y)
    ) / 2.0

    it = cv2.filter2D(img2, -1, kernel_t) - \
         cv2.filter2D(img1, -1, kernel_t)

    u = np.zeros_like(img1)
    v = np.zeros_like(img1)

    for _ in range(iterations):

        u_avg = cv2.blur(u, (3, 3))
        v_avg = cv2.blur(v, (3, 3))

        denominator = alpha**2 + ix**2 + iy**2

        temp = (ix * u_avg + iy * v_avg + it) / (
            denominator + 1e-12
        )

        u = u_avg - ix * temp
        v = v_avg - iy * temp

    return np.stack((u, v), axis=-1)


# ---------- Farneback Algorithm ----------

def farneback_flow(img1, img2):

    return cv2.calcOpticalFlowFarneback(
        img1, img2, None,
        0.5, 3, 15, 3, 5, 1.2, 0
    )


# ---------- Evaluation Metrics ----------

def calculate_errors(predicted, ground_truth):

    valid = (
        np.isfinite(ground_truth).all(axis=2) &
        (np.linalg.norm(ground_truth, axis=2) < 1e9)
    )

    if not np.any(valid):
        return np.nan, np.nan

    p = predicted[valid]
    g = ground_truth[valid]

    epe = np.mean(np.linalg.norm(p - g, axis=1))

    dot = np.sum(p * g, axis=1) + 1.0
    norm_p = np.sqrt(np.sum(p**2, axis=1) + 1.0)
    norm_g = np.sqrt(np.sum(g**2, axis=1) + 1.0)

    cosine = np.clip(dot / (norm_p * norm_g), -1.0, 1.0)

    angular_error = np.mean(np.degrees(np.arccos(cosine)))

    return float(epe), float(angular_error)


# ---------- Visualization ----------

def save_flow_image(flow, filename):

    magnitude, angle = cv2.cartToPolar(
        flow[..., 0], flow[..., 1]
    )

    hsv = np.zeros(
        (flow.shape[0], flow.shape[1], 3),
        dtype=np.uint8
    )

    hsv[..., 0] = angle * 180 / np.pi / 2
    hsv[..., 1] = 255

    hsv[..., 2] = cv2.normalize(
        magnitude, None, 0, 255, cv2.NORM_MINMAX
    )

    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    cv2.imwrite(filename, image)


# ---------- Main Experiment ----------

def main():

    sequences = find_sequences(DATASET_DIR)

    if not sequences:
        print("No valid sequences found.")
        print("Expected: im0.png, im1.png and flow.flo or gt.flo")
        return

    results = []

    for name, im0_path, im1_path, gt_path in sequences:

        print("Processing:", name)

        img1 = cv2.imread(str(im0_path), cv2.IMREAD_GRAYSCALE)
        img2 = cv2.imread(str(im1_path), cv2.IMREAD_GRAYSCALE)
        gt = read_flo(gt_path)

        if img1 is None or img2 is None:
            print("Could not read images:", name)
            continue

        if img1.shape != img2.shape or gt.shape[:2] != img1.shape:
            print("Image and ground truth sizes do not match:", name)
            continue

        sequence_dir = os.path.join(OUTPUT_DIR, name)
        os.makedirs(sequence_dir, exist_ok=True)

        # Horn-Schunck experiments
        for alpha in ALPHAS:

            for iterations in ITERATIONS_LIST:

                flow = horn_schunck(
                    img1, img2, alpha, iterations
                )

                epe, ae = calculate_errors(flow, gt)

                results.append([
                    name, "Horn-Schunck",
                    alpha, iterations, epe, ae
                ])

                filename = (
                    f"HS_alpha_{alpha}_iter_{iterations}.png"
                )

                save_flow_image(
                    flow,
                    os.path.join(sequence_dir, filename)
                )

        # Farneback comparison
        flow_fb = farneback_flow(img1, img2)

        epe_fb, ae_fb = calculate_errors(flow_fb, gt)

        results.append([
            name, "Farneback",
            np.nan, np.nan, epe_fb, ae_fb
        ])

        save_flow_image(
            flow_fb,
            os.path.join(sequence_dir, "Farneback.png")
        )

    # Save CSV results
    csv_path = os.path.join(OUTPUT_DIR, "results.csv")

    with open(csv_path, "w", newline="") as f:

        writer = csv.writer(f)

        writer.writerow([
            "Sequence", "Method", "Alpha",
            "Iterations", "EPE", "Angular Error"
        ])

        writer.writerows(results)

    # Summary CSV
    with open(
        os.path.join(OUTPUT_DIR, "summary.csv"),
        "w", newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "Method", "Alpha", "Iterations",
            "Mean EPE", "Mean Angular Error"
        ])

        groups = {}

        for row in results:

            key = (row[1], row[2], row[3])
            groups.setdefault(key, []).append(row)

        for key, values in groups.items():

            epe_values = [x[4] for x in values if np.isfinite(x[4])]
            ae_values = [x[5] for x in values if np.isfinite(x[5])]

            mean_epe = np.mean(epe_values) if epe_values else np.nan
            mean_ae = np.mean(ae_values) if ae_values else np.nan

            writer.writerow([
                key[0], key[1], key[2],
                mean_epe, mean_ae
            ])

    # Plot EPE against Alpha
    for iterations in ITERATIONS_LIST:

        x = []
        y = []

        for alpha in ALPHAS:

            values = [
                row[4] for row in results
                if row[1] == "Horn-Schunck"
                and row[2] == alpha
                and row[3] == iterations
                and np.isfinite(row[4])
            ]

            x.append(alpha)
            y.append(np.mean(values) if values else np.nan)

        plt.plot(x, y, marker="o", label=f"{iterations} iterations")

    plt.xlabel("Alpha")
    plt.ylabel("Mean Endpoint Error (EPE)")
    plt.title("Horn-Schunck: EPE vs Alpha")
    plt.legend()
    plt.grid(True)

    plt.savefig(
        os.path.join(OUTPUT_DIR, "EPE_vs_Alpha.png"),
        dpi=200
    )

    plt.close()

    print("Experiments completed.")
    print("Results saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
