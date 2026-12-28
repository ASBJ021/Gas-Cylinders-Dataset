# Gas-Cylinders > 2026-12-26 1:04pm
https://universe.roboflow.com/akash-bhansali-7taet/gas-cylinders-dd5gg

Provided by a Roboflow user
License: Platform Dataset License 1.0

# Gas Cylinders Detection Dataset

## Overview
The **Gas-Cylinders** dataset is a specialized, compact computer vision dataset designed for object detection tasks. It focuses on identifying and localizing pressurized gas cylinders within challenging environments such as mixed waste streams and cluttered industrial scenes.

This dataset serves as a benchmark or initial training set for safety monitoring, sorting automation, and hazard detection in recycling facilities and industrial plants.

## Dataset Structure

- **Task Type**: Object Detection
- **Classes**: `Gas-Cylinders`
- **Total Images**: 25 high-resolution JPG images
- **Annotation Format**: YOLO format (`.txt` files containing normalized bounding box coordinates)

### Directory Layout

| Path | Content |
|---|---|
| `train/images`, `valid/images` | Training and validation images. Images prefixed with `cyl_` contain gas cylinders; images prefixed with `neg_` represent hard negatives (cluttered scenes without cylinders). |
| `train/labels`, `valid/labels` | Corresponding YOLO annotation text files (one per image). Hard negative samples contain empty text files. |
| `LABELING_GUIDELINE.md` | Detailed annotation guidelines outlining bounding box criteria and edge cases. |

## Data Characteristics & Collection
- **Source**: Sourced and curated from diverse public image collections to reflect varying angles, lighting conditions, and partial occlusions.
- **Negative Sampling**: Includes deliberate hard negatives to reduce false positives in highly cluttered non-target environments.