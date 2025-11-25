# Gaze-Based Intent Detection for Robotic Manipulation

This project implements a **gaze-controlled robotic manipulation system**, combining **Kalman-filtered gaze tracking**, **fixation detection**, **object detection**, and **robotic pick-and-place control**.  
Originally developed during my engineering degree, the system simulates a full HRI pipeline where a user manipulates objects using only their **eye gaze**.

<div align="center">
  <img src="figures/system_architecture.png" width="600">
</div>

---

## 🧠 Project Overview

The system integrates several robotics and perception components:

### **1. Gaze Tracking & Filtering**
- Real-time gaze data from an eye tracker  
- Adaptive **Kalman filter** to reduce noise  
- Stabilised gaze coordinates used for target selection

### **2. Fixation Detection**
- Detects gaze fixations (≥ 1.5s)  
- Fixations trigger image capture and intent recognition

### **3. Object Detection (YOLO / Roboflow)**
- Fixation triggers an image capture  
- Image sent to a YOLOv8 (Roboflow) cloud model  
- Detects wooden cubes and returns bounding boxes + confidence  

<div align="center">
  <img src="figures/object_detection_example.png" width="500">
</div>

### **4. Robotic Manipulation Logic**
- If gaze fixates on an object → **pick up**  
- If holding and fixating on another object → **stack on top**  
- If holding and fixating on empty space → **place on ground**  
- Includes logic for:
  - centering on a block  
  - gripper control  
  - approach and retreat movements  

### **5. MATLAB 2D Simulation**
Since the physical hardware became unavailable, the system is fully reproduced in MATLAB:

- Gaze-path replay from CSV  
- Kalman-filtered gaze  
- Fixation detection  
- Pick-up and place simulation  
- Stack formation  
- Logging to `sim_log.csv`

This allows experimentation without the robot hardware.

---

## 📁 Repository Structure
```text
.
├── README.md
│
├── figures/
│   ├── object_detection_example.png
│   └── system_architecture.png
│
├── python/
│   └── final_code.py
│
└── matlab/
    ├── AdaptiveKalmanFilter.m
    ├── main.m
    ├── making_gaze_data.m
    └── simulated_gaze.xlsx
```
> Note: The xArm API (`from xarm.wrapper import XArmAPI`) requires the vendor SDK.
