# test_pose.py
from pose_detector import PoseDetector
import os, shutil

print("Step 1: Initializing PoseDetector...")
detector = PoseDetector()
print("SUCCESS - PoseDetector ready!\n")

# -------------------------------------------------------
# CHANGE THIS to any photo on your computer
# It should be a full-body photo for best results
# Examples:
#   test_image = r"C:\Users\Medhavi gupta\Pictures\myphoto.jpg"
#   test_image = r"D:\photos\standing.jpg"
# -------------------------------------------------------
test_image = r"C:\Users\Medhavi gupta\OneDrive\Pictures\Ash.jpg"
# test_image = r"C:\Users\Medhavi gupta\Pictures\myphoto.jpg"

# Copy it into the backend folder for easy access
local_copy = "test_person.jpg"
if not os.path.exists(local_copy):
    shutil.copy(test_image, local_copy)
    print(f"Copied photo to: {local_copy}\n")

print("Step 2: Running pose detection...")
keypoints, annotated = detector.detect_pose(local_copy)

if keypoints:
    print("\nSUCCESS - Body detected!")
    print("Found these body points:")
    for name, coords in keypoints.items():
        print(f"   {name}: x={coords[0]}, y={coords[1]}")
    
    m = detector.get_body_measurements(keypoints)
    print(f"\nBody measurements:")
    print(f"   Shoulder width : {m['shoulder_width']} pixels")
    print(f"   Torso height   : {m['torso_height']} pixels")
    print(f"   Chest center   : ({m['chest_center_x']}, {m['chest_center_y']})")
    
    # Save the annotated image so you can see the skeleton
    import cv2
    cv2.imwrite("pose_result.jpg", annotated)
    print(f"\nSkeleton image saved as: pose_result.jpg")
    print("Open that file to see the detected pose drawn on your photo!")
else:
    print("\nNo body detected. Tips:")
    print("  - Use a clear full-body photo")
    print("  - Person should be fully visible")
    print("  - Plain background works best")

print("\n--- All done! If you see keypoints above, run: python app.py ---")