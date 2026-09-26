import os
import sys
import time
import cv2
from fer.fer import FER
import pandas as pd

def main():
    # 1. Initialize Camera (Try index 0, fallback to 1 if needed)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    # 2. Initialize Emotion Detector
    detector = FER(mtcnn=True)

    # Variables for logging throttling
    logs = []
    last_logged_time = 0

    # Define window name and configure it for Full Screen
    window_name = "Live Emotion Detection"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    print("--- Emotion Detection Started ---")
    print("Press 'Q' while clicking on the camera window to quit and save report.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame from camera.")
                break

            # FER requires RGB, OpenCV uses BGR
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            try:
                # Detect emotions
                results = detector.detect_emotions(rgb_frame)

                if results:
                    # Focus on the first detected face
                    face = results[0]
                    x, y, w, h = face["box"]
                    emotions = face["emotions"]

                    # Find the dominant emotion
                    dominant_emotion = max(emotions, key=emotions.get)

                    # Draw bounding box around the face
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

                    # Display the dominant emotion text
                    text = f"{dominant_emotion.upper()} ({int(emotions[dominant_emotion]*100)}%)"
                    cv2.putText(
                        frame,
                        text,
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                    )

                    # Log once every second
                    current_time = time.time()
                    if current_time - last_logged_time >= 1.0:
                        logs.append(
                            {
                                "Timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                                "Dominant Emotion": dominant_emotion,
                                "Happy": round(emotions.get("happy", 0), 3),
                                "Sad": round(emotions.get("sad", 0), 3),
                                "Angry": round(emotions.get("angry", 0), 3),
                                "Fear": round(emotions.get("fear", 0), 3),
                                "Surprise": round(emotions.get("surprise", 0), 3),
                                "Disgust": round(emotions.get("disgust", 0), 3),
                                "Neutral": round(emotions.get("neutral", 0), 3),
                            }
                        )
                        last_logged_time = current_time

                else:
                    # Feedback when no face is in view
                    cv2.putText(
                        frame,
                        "Searching for face...",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2,
                    )

            except Exception as e:
                print(f"Detection Error: {e}")

            # Display the live feed in the full-screen window
            cv2.imshow(window_name, frame)

            # Check for 'Q' key press OR if user closed the window manually via 'X'
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or cv2.getWindowProperty(
                window_name, cv2.WND_PROP_VISIBLE
            ) < 1:
                break

    finally:
        # Crucial: Ensure camera is ALWAYS released even if an unexpected crash happens
        cap.release()
        cv2.destroyAllWindows()

    # ==========================================
    # Generate Excel Report
    # ==========================================
    if logs:
        try:
            df = pd.DataFrame(logs)

            # Safer method to get directory path across different IDEs/environments
            if "__file__" in globals():
                script_dir = os.path.dirname(os.path.abspath(__file__))
            else:
                script_dir = os.getcwd()  # Fallback to current working directory

            file_name = os.path.join(
                script_dir, f"Emotion_Report_{int(time.time())}.xlsx"
            )

            # Fixed line: Removed the duplicate outer function call
            df.to_excel(file_name, index=False, engine="openpyxl")

            print("\n" + "=" * 40)
            print(" REPORT GENERATED SUCCESSFULLY")
            print(f" Saved Location: {file_name}")
            print("=" * 40)

        except Exception as e:
            print(f"\nExcel Save Error: {e}")
    else:
        print("\nNo emotion data recorded. Report skipped.")

if __name__ == "__main__":
    main()