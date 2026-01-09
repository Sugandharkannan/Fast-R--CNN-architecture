import os
import cv2
import torch
from models.model import get_model

CLASSES = [
    "__background__",
    "Elephant", "Fox", "Lion", "Tiger", "Giraffe", "Zebra",
    "Crocodile", "Bear", "Rhinoceros", "Ostrich", "Hedgehog",
    "Leopard", "Lynx", "Cheetah", "Human"
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def run_inference(model_path="weights/faster_rcnn_human_animal.pth", 
                  test_videos_dir="test_videos",
                  output_dir="outputs",
                  confidence_threshold=0.6):
    """
    Run inference on videos
    
    Args:
        model_path: Path to the trained model weights
        test_videos_dir: Directory containing test videos
        output_dir: Directory to save output videos
        confidence_threshold: Minimum confidence score for detections
    """
    # Load model
    model = get_model(num_classes=16)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    model.load_state_dict(
        torch.load(model_path, map_location=DEVICE)
    )
    model.to(DEVICE)
    model.eval()
    
    print(f"Model loaded from {model_path}")
    print(f"Using device: {DEVICE}")

    os.makedirs(output_dir, exist_ok=True)
    
    if not os.path.exists(test_videos_dir):
        print(f"Warning: Test videos directory '{test_videos_dir}' not found.")
        return
    
    video_files = [f for f in os.listdir(test_videos_dir) 
                   if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))]
    
    if len(video_files) == 0:
        print(f"No video files found in '{test_videos_dir}'")
        return
    
    print(f"Found {len(video_files)} video(s) to process")

    for video_name in video_files:
        video_path = os.path.join(test_videos_dir, video_name)
        output_path = os.path.join(output_dir, video_name)
        
        print(f"\nProcessing: {video_name}")
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"  Error: Could not open video {video_name}")
            continue
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        with torch.no_grad():
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                if frame_count % 30 == 0:
                    print(f"  Processing frame {frame_count}/{total_frames}")

                # Preprocess image
                img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img_tensor = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1) / 255.0
                img_tensor = img_tensor.unsqueeze(0).to(DEVICE)

                # Run inference
                outputs = model(img_tensor)[0]

                # Draw detections
                for box, label, score in zip(
                    outputs["boxes"],
                    outputs["labels"],
                    outputs["scores"]
                ):
                    if score > confidence_threshold:
                        x1, y1, x2, y2 = box.int().cpu().tolist()
                        class_name = CLASSES[label.item()] if label.item() < len(CLASSES) else "Unknown"
                        score_val = score.item()

                        # Draw bounding box
                        cv2.rectangle(
                            frame, (x1, y1), (x2, y2),
                            (0, 255, 0), 2
                        )
                        # Draw label
                        label_text = f"{class_name} {score_val:.2f}"
                        (text_width, text_height), _ = cv2.getTextSize(
                            label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
                        )
                        cv2.rectangle(
                            frame, (x1, y1 - text_height - 10), 
                            (x1 + text_width, y1),
                            (0, 255, 0), -1
                        )
                        cv2.putText(
                            frame, label_text,
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 0, 0), 2
                        )

                out.write(frame)

        cap.release()
        out.release()
        print(f"  Saved output to: {output_path}")
    
    print(f"\nInference completed! Outputs saved to '{output_dir}'")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run inference on videos")
    parser.add_argument("--model", type=str, default="weights/faster_rcnn_human_animal.pth",
                        help="Path to model weights")
    parser.add_argument("--input", type=str, default="test_videos",
                        help="Directory containing test videos")
    parser.add_argument("--output", type=str, default="outputs",
                        help="Directory to save output videos")
    parser.add_argument("--confidence", type=float, default=0.6,
                        help="Confidence threshold for detections")
    
    args = parser.parse_args()
    
    run_inference(
        model_path=args.model,
        test_videos_dir=args.input,
        output_dir=args.output,
        confidence_threshold=args.confidence
    )
