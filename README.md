# Image-Utils

General-purpose utilities for dataset preparation, inference, file management, and image tiling.

## Structure

### Dataset Utilities
- **cocosplit.py** -- Split COCO-format annotations into train/val
- **coco_image_extractor.py** -- Extract images from COCO datasets
- **GenerateLabels.py** -- Generate label files from annotations
- **Images_Rename_all.py / Images_Rename_splits.py** -- Batch image renaming
- **Images_mapping.py / Images_mapping_yolo.py** -- Map image names to YOLO format
- **Image_random_copy.py** -- Randomly sample and copy images
- **Annotation_error.py** -- Detect annotation errors

### Inference
- **image_inference.py / single_image_inference.py** -- Run model inference on images
- **inference from dataframe.py / inference_from_dataframe_d2.py** -- Batch inference from dataframe listings
- **inference_FP.py** -- False positive analysis
- **import super_gradients.py** -- YOLO-NAS model setup
- **yolo-nas lib modification.py** -- Custom modifications to YOLO-NAS library

### Prediction & Metrics
- **pickle_predictions.py / pickle_predictions_train.py** -- Serialize predictions
- **save_predictions.py** -- Save prediction results
- **metrics from predictions_total.py / _mixed.py / _groups.py** -- Compute metrics from saved predictions
- **bbxoes_count.py** -- Bounding box count statistics

### File Operations
- **copyScript.py / copy from dataframe.py** -- File copy utilities
- **searchScript.py** -- Search CSV files for matching entries
- **ImageFinderCopier.py** -- Find and copy images by name
- **iterate_over_txt.py / Cut_from_dataframe.py** -- Text/dataframe processing
- **movieCreator.py** -- Create video from image frames
- **image_resolution_stats.py** -- Image resolution statistics

### Tiling
- **tiling/** -- Image slicing tools (CV2slice.py, empatchez.py, image_slice.py) with sample outputs

## Requirements

- Python 3.x (pandas, numpy, supervision, super_gradients, opencv-python, PIL/Pillow)
