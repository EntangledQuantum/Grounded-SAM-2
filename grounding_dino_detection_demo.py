import os
import cv2
import torch
import numpy as np
import supervision as sv
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection 
from utils.video_utils import create_video_from_images
from utils.common_utils import CommonUtils


"""
Hand Detection Script using Grounding DINO only
This script processes video frames and detects hands using Grounding DINO,
then draws bounding boxes and labels on the frames to generate an output video.
"""

def main():
    """
    Step 1: Environment settings and model initialization
    """
    # Set up device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Use bfloat16 for better performance on CUDA
    if device == "cuda":
        torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()
        
        if torch.cuda.get_device_properties(0).major >= 8:
            # Turn on tfloat32 for Ampere GPUs
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    # Initialize Grounding DINO model from HuggingFace
    model_id = "IDEA-Research/grounding-dino-tiny"
    print("Loading Grounding DINO model...")
    processor = AutoProcessor.from_pretrained(model_id)
    grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device)
    print("Model loaded successfully!")

    """
    Step 2: Setup directories and parameters
    """
    # VERY important: text queries need to be lowercased + end with a dot
    text = "hand."
    
    # Input directory containing video frames
    video_dir = "/home/cognitron/Projects/AI_Projects/Video_analytics/ai_video_analytics/media/hand"
    
    # Output directory for annotated frames
    output_dir = "./outputs/grounding_dino_only"
    result_dir = os.path.join(output_dir, "annotated_frames")
    
    # Output video path
    output_video_path = os.path.join(output_dir, f"hand_detection_output_{text}.mp4")
    
    # Create output directories
    CommonUtils.creat_dirs(output_dir)
    CommonUtils.creat_dirs(result_dir)

    # Detection thresholds
    box_threshold = 0.45  # Confidence threshold for bounding boxes
    text_threshold = 0.85  # Confidence threshold for text matching

    """
    Step 3: Load video frames
    """
    # Scan all image frames in the directory
    frame_names = [
        p for p in os.listdir(video_dir)
        if os.path.splitext(p)[-1] in [".jpg", ".jpeg", ".JPG", ".JPEG", ".png", ".PNG"]
    ]
    frame_names.sort(key=lambda p: int(os.path.splitext(p)[0]))
    
    print(f"Total frames to process: {len(frame_names)}")

    # Initialize supervision annotators for drawing
    box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator(text_thickness=2, text_scale=0.7)

    """
    Step 4: Process each frame with Grounding DINO
    """
    for frame_idx, frame_name in enumerate(frame_names):
        print(f"Processing frame {frame_idx + 1}/{len(frame_names)}: {frame_name}")
        
        # Load the image
        img_path = os.path.join(video_dir, frame_name)
        image = Image.open(img_path)
        image_rgb = np.array(image.convert("RGB"))
        
        # Run Grounding DINO detection
        inputs = processor(images=image, text=text, return_tensors="pt").to(device)
        
        with torch.no_grad():
            outputs = grounding_model(**inputs)
        
        # Post-process the detection results
        results = processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[image.size[::-1]]  # (height, width)
        )
        
        # Extract bounding boxes, scores, and labels
        boxes = results[0]["boxes"].cpu().numpy()  # (N, 4) in xyxy format
        scores = results[0]["scores"].cpu().numpy()  # (N,)
        labels = results[0]["labels"]  # List of N labels
        
        # Convert to OpenCV format for drawing
        img_cv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        
        # Draw detections if any were found
        if len(boxes) > 0:
            # Create supervision Detections object
            detections = sv.Detections(
                xyxy=boxes,
                confidence=scores,
                class_id=np.arange(len(boxes))  # Assign unique IDs to each detection
            )
            
            # Create labels with class name and confidence score
            detection_labels = [
                f"{label} {score:.2f}" 
                for label, score in zip(labels, scores)
            ]
            
            # Annotate the frame with boxes
            annotated_frame = box_annotator.annotate(
                scene=img_cv.copy(), 
                detections=detections
            )
            
            # Annotate the frame with labels
            annotated_frame = label_annotator.annotate(
                scene=annotated_frame,
                detections=detections,
                labels=detection_labels
            )
            
            print(f"  -> Detected {len(boxes)} hand(s)")
        else:
            # No detections, use original frame
            annotated_frame = img_cv.copy()
            print(f"  -> No hands detected")
        
        # Add frame counter to the image
        cv2.putText(
            annotated_frame,
            f"Frame: {frame_idx + 1}/{len(frame_names)}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )
        
        # Save the annotated frame
        output_frame_path = os.path.join(result_dir, frame_name)
        cv2.imwrite(output_frame_path, annotated_frame)
    
    print(f"\nAnnotated frames saved to: {result_dir}")

    """
    Step 5: Create output video from annotated frames
    """
    print("\nCreating output video...")
    create_video_from_images(result_dir, output_video_path, frame_rate=15)
    print(f"Output video saved to: {output_video_path}")
    print("\nProcessing complete!")


if __name__ == "__main__":
    main()
