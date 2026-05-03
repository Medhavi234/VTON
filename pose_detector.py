# pose_detector.py
# Uses Google's MediaPipe to find 33 body landmarks (keypoints)

import cv2
import mediapipe as mp
import numpy as np

class PoseDetector:
    def __init__(self):
        # Initialize MediaPipe Pose solution
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=True,      # True for single images
            model_complexity=1,           # 0=fast, 1=balanced, 2=accurate
            min_detection_confidence=0.5  # Minimum confidence to detect person
        )
        self.mp_draw = mp.solutions.drawing_utils

    def detect_pose(self, image_path):
        """
        Takes an image path, returns:
        - keypoints: list of (x, y) body landmark positions
        - annotated_image: image with skeleton drawn on it
        """
        # Read image
        image = cv2.imread(image_path)
        h, w = image.shape[:2]

        # Convert BGR to RGB (MediaPipe needs RGB)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Run pose detection
        results = self.pose.process(image_rgb)

        keypoints = {}

        if results.pose_landmarks:
            # Extract important body points
            landmarks = results.pose_landmarks.landmark

            # Key points we need for clothing overlay
            keypoints = {
                'left_shoulder':  (int(landmarks[11].x * w), int(landmarks[11].y * h)),
                'right_shoulder': (int(landmarks[12].x * w), int(landmarks[12].y * h)),
                'left_hip':       (int(landmarks[23].x * w), int(landmarks[23].y * h)),
                'right_hip':      (int(landmarks[24].x * w), int(landmarks[24].y * h)),
                'left_wrist':     (int(landmarks[15].x * w), int(landmarks[15].y * h)),
                'right_wrist':    (int(landmarks[16].x * w), int(landmarks[16].y * h)),
                'neck':           (int(landmarks[0].x * w),  int(landmarks[0].y * h)),
            }

            # Draw skeleton on image for visualization
            self.mp_draw.draw_landmarks(
                image, results.pose_landmarks, self.mp_pose.POSE_CONNECTIONS
            )

        return keypoints, image

    def get_body_measurements(self, keypoints):
        """
        Calculate body width and height from keypoints.
        This helps us know how much to stretch/shrink the clothing.
        """
        if not keypoints:
            return None

        shoulder_width = abs(
            keypoints['right_shoulder'][0] - keypoints['left_shoulder'][0]
        )
        torso_height = abs(
            keypoints['left_hip'][1] - keypoints['left_shoulder'][1]
        )

        return {
            'shoulder_width': shoulder_width,
            'torso_height': torso_height,
            'chest_center_x': (keypoints['left_shoulder'][0] + keypoints['right_shoulder'][0]) // 2,
            'chest_center_y': (keypoints['left_shoulder'][1] + keypoints['right_shoulder'][1]) // 2,
        }