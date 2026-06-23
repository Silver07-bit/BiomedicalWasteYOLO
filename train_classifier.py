from ultralytics import YOLO


def main():
    # 1. Load the pre-trained YOLOv8 classification baseline weights
    model = YOLO("yolov8n-cls.pt")

    print("--- Starting YOLO Classification Training Loop ---")

    # 2. Kick off training on your processed desktop dataset
    model.train(
        data=r"C:\Users\Ruma Ghosh\Desktop\yolo_classification",
        epochs=50,  # Number of times the model cycles through the dataset
        imgsz=224,  # Standard pixel dimensions for image classification
        batch=16,  # Processes 16 images at a time
        device='cpu'  # Processes using your standard computer CPU core
    )

    print("\n--- Training Complete! ---")
    print("Your trained model weights are saved at: runs/classify/train/weights/best.pt")


if __name__ == "__main__":
    main()