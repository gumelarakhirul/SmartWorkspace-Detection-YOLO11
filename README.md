# Smart Workspace Detection

A YOLO11 computer vision project for detecting desk items and lab equipment and assessing workspace tidiness.

## Start here

[Open `P5_Object_Detection_YOLO11.ipynb`](P5_Object_Detection_YOLO11.ipynb)

Compare the training notebook with [the real-time detection script](realtime_meja.py). Check the class labels in the [dataset](dataset) against the model before interpreting predictions.

## Check the dataset

Run `python check_pairs.py` before training. It compares image and label stems within each split, including negative examples with empty label files. It checks file pairing only, not annotation contents. The current split sizes are 485 train, 118 validation and 86 test images.

## Live inference on Windows

The capture code uses DirectShow and searches for a camera whose name includes Iriun. Start the Iriun client and connect the camera first. In a Python environment with a compatible PyTorch build, run the following from the project root.

```sh
python -m pip install ultralytics opencv-python cv2-enumerate-cameras numpy
python realtime_meja.py --list-kamera
python realtime_meja.py --model best.pt --conf 0.40
```

The expected label order is keyboard, mouse, pc, monitor. Compare [data.yaml](dataset/data.yaml) before using another trusted weights file. Use + or - to adjust confidence. Press Q or Esc to quit.

## Notebook setup

Open the notebook in Jupyter with a Python kernel. Check its imports and dataset paths before running cells in order. Keep the original data files unchanged.
