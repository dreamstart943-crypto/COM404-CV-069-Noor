
# Implementing Horn-Schunck Optical Flow

**Project Code:** CV-069  
**Course:** Computer Vision

## 1. Project Description

This project implements the Horn-Schunck Optical Flow algorithm using Python and NumPy.

The main objective is to estimate motion between two consecutive image frames and compare the results with the OpenCV Farneback algorithm.

## 2. Dataset

The project uses the Middlebury Optical Flow Dataset, which provides image sequences and ground-truth optical flow.

Dataset source:
https://vision.middlebury.edu/flow/

### Expected Dataset Structure

Each sequence folder must contain:

- `im0.png` - First image frame.
- `im1.png` - Second image frame.
- `flow.flo` or `gt.flo` - Ground-truth optical flow.

The dataset folder should be named `Middlebury`.

## 3. Algorithms

### Horn-Schunck

Horn-Schunck is a global optical flow algorithm based on:

- Brightness Constancy.
- Motion Smoothness.

The algorithm estimates horizontal and vertical motion components (u and v) iteratively.

### Farneback

The OpenCV Farneback method is used as a comparison algorithm for dense optical flow estimation.

## 4. Experimental Parameters

The implementation tests the following Alpha values:

- 0.5
- 1.0
- 2.0
- 5.0

The tested iteration counts are:

- 50
- 100
- 200

## 5. Evaluation Metrics

The algorithms are evaluated using:

- **Endpoint Error (EPE):** Measures the distance between estimated and ground-truth flow vectors.
- **Angular Error:** Measures the angular difference between estimated and ground-truth motion vectors.

Lower error values indicate better accuracy.

## 6. Project Outputs

The program generates a `results` folder containing:

- Optical flow visualization images.
- `results.csv` - Individual experiment results.
- `summary.csv` - Summary of evaluation metrics.
- `EPE_vs_Alpha.png` - EPE comparison plot.

## 7. Requirements

Install the required Python libraries:

```bash
pip install numpy opencv-python matplotlib
```

## 8. How to Run

1. Download the Middlebury dataset.
2. Place the dataset in the project directory.
3. Make sure the folder is named `Middlebury`.
4. Run:

```bash
python horn_schunck_optical_flow.py
```

## 9. Limitations

The program expects a specific dataset folder structure and filenames. The results depend on the availability and correct dimensions of the ground-truth flow files.

Horn-Schunck may produce overly smooth motion estimates in areas with complex motion.

## 10. References

1. Middlebury Optical Flow Dataset: https://vision.middlebury.edu/flow/
2. Horn, B. K. P., and Schunck, B. G. (1981). Determining Optical Flow. Artificial Intelligence, 17(1-3), 185-203.
3. OpenCV Documentation: https://docs.opencv.org/
