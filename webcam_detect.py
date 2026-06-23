import cv2
from ultralytics import YOLO


def main():
    # 1. Load your highly accurate trained classification model
    model_path = r"C:\Users\Ruma Ghosh\runs\classify\train-2\weights\best.pt"
    model = YOLO(model_path)

    # 2. Initialize the laptop webcam (0 is usually the default built-in camera)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Press 'q' to exit the live video feed.")

    while True:
        # Capture frame-by-frame from the camera
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        # 3. Pass the current frame directly into the YOLO classification model
        # verbose=False keeps the console clean by hiding frame-by-frame log dumps
        results = model(frame, verbose=False)

        for result in results:
            # Check if classification probabilities exist
            if result.probs is not None:
                # Get the top predicted class index, its name, and confidence score
                top_idx = result.probs.top1
                class_name = result.names[top_idx]
                confidence = result.probs.top1conf.item()

                # 4. Draw the classification text onto the live video frame
                text = f"{class_name}: {confidence * 100:.1f}%"

                # Using OpenCV to place green text at the top-left corner (x=30, y=50)
                cv2.putText(
                    frame,
                    text,
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,  # Font scale factor
                    (0, 255, 0),  # Bright Green color in BGR format
                    2,  # Thickness of line strokes
                    cv2.LINE_AA
                )

        # 5. Display the annotated frame in a window
        cv2.imshow("Real-Time Pharmaceutical Waste Classification", frame)

        # Break the loop immediately if the user presses the 'q' key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Clean up and release the camera hardware resources
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()