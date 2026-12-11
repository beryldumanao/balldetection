# Ball Color Detection (Python + OpenCV)

A simple real-time ball color detection application built with **Python and OpenCV**. This project uses a webcam or USB camera to detect objects based on their colors and display a bounding box with the corresponding label.

## Application Preview

![Ball Color Detection Preview](balldetection.jpg)

## Features

- **Red Ball** → Displays a red bounding box with the label `RED BALL`.
- **Blue Ball** → Displays a blue bounding box with the label `BLUE BALL`.
- **Other Colors** → Displays a yellow bounding box with the label `OTHER BALL`.
- No bounding box is displayed when no object is detected.
- Real-time object detection using a webcam or USB camera.
- HSV Color Space for more effective color identification.

## 1. Requirements

Make sure your system has the following installed:

- Python 3.9 or newer
- Webcam or USB camera
- pip (Python Package Installer)

## 2. Installation

First, clone this repository:

```bash
git clone https://github.com/beryl-dumanao/balldetection.git
```

Navigate to the project directory:

```bash
cd balldetection
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Alternatively, install the libraries manually:

```bash
python -m pip install opencv-python numpy
```

## 3. Running the Program

To use the default computer camera:

```bash
python balldetection.py
```

To use an external USB camera:

```bash
python balldetection.py --source 1
```

**Note:** Make sure your camera is not being used by another application. Press the `q` key in the camera window to stop the program.

## 4. How It Works

1. The program initializes the camera using `cv2.VideoCapture()`.
2. Each camera frame is converted from BGR to HSV color space.
3. Color masks are created for red and blue objects using `cv2.inRange()`.
4. Morphological operations are applied to reduce noise in the detection masks.
5. `cv2.findContours()` identifies the detected object regions.
6. The largest contour that passes the minimum area threshold is selected.
7. A bounding box and label are drawn around the detected object.
8. If no red or blue object is detected, the program attempts to detect other colors and assigns the `OTHER BALL` label.

## 5. Configuration

You can adjust the detection parameters in `balldetection.py`:

```python
CAMERA_INDEX = 0
MIN_CONTOUR_AREA = 800
```

Parameter descriptions:

- `CAMERA_INDEX = 0` uses the computer's default camera.
- `CAMERA_INDEX = 1` can be used for an external camera.
- `MIN_CONTOUR_AREA = 800` defines the minimum contour area required for an object to be detected.

If too much noise is detected, increase the `MIN_CONTOUR_AREA` value. If the ball is difficult to detect, try decreasing it.

The HSV ranges for red and blue can also be adjusted depending on lighting conditions and object colors.

## 6. Notes and Limitations

- Detection accuracy depends on lighting conditions, reflections, camera distance, and background colors.
- `OTHER BALL` detection is a simple approach for identifying objects with colors other than red and blue.
- The program does not verify whether a detected object is actually spherical.
- When multiple objects are present, the program selects one candidate based on the largest contour area.
- For more stable results, use a background with colors that do not resemble the detected objects and maintain consistent lighting.

## 7. Project Structure

```text
balldetection/
│
├── balldetection.py
├── balldetection.jpg
├── requirements.txt
└── README.md
```

## 8. Technologies Used

- **Python** – Main programming language.
- **OpenCV** – Image processing and object detection.
- **NumPy** – Array operations and image data processing.
- **HSV Color Space** – Color identification.
- **Contour Detection** – Object region detection.

---

**Developed by Beryl Dumanao**
