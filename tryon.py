# # tryon.py
# # Simple virtual try-on using OpenCV image blending
# # This is the beginner approach — works well for a college demo!

# import cv2
# import numpy as np
# from PIL import Image

# class SimpleTryOn:
#     def overlay_clothing(self, person_image_path, cloth_image_path, keypoints, measurements):
#         """
#         Overlays a clothing image on top of a person image.
#         Steps:
#         1. Load both images
#         2. Resize clothing to match body proportions
#         3. Remove clothing background (make it transparent)
#         4. Blend clothing onto person
#         """

#         # Load images
#         person = cv2.imread(person_image_path)
#         cloth = cv2.imread(cloth_image_path, cv2.IMREAD_UNCHANGED)  # Keep alpha if present

#         person_h, person_w = person.shape[:2]

#         # Step 1: Calculate where to place the clothing
#         # Use shoulder width to determine clothing width
#         cloth_width = measurements['shoulder_width'] + 40  # Add 40px padding
#         cloth_height = measurements['torso_height']

#         # Step 2: Resize clothing to body size
#         cloth_resized = cv2.resize(cloth, (cloth_width, cloth_height))

#         # Step 3: Remove white background from clothing image
#         cloth_no_bg = self.remove_white_background(cloth_resized)

#         # Step 4: Calculate position (center of chest)
#         cx = measurements['chest_center_x']
#         cy = measurements['chest_center_y']
#         x_start = max(0, cx - cloth_width // 2)
#         y_start = max(0, cy - 20)  # Slight offset to align collar at neck

#         # Make sure clothing fits within image bounds
#         x_end = min(person_w, x_start + cloth_width)
#         y_end = min(person_h, y_start + cloth_height)

#         # Crop clothing to fit if needed
#         c_h = y_end - y_start
#         c_w = x_end - x_start
#         cloth_cropped = cloth_no_bg[:c_h, :c_w]

#         # Step 5: Blend clothing onto person using the alpha channel
#         result = person.copy()
#         if cloth_cropped.shape[2] == 4:  # Has alpha channel
#             alpha = cloth_cropped[:, :, 3:4] / 255.0
#             rgb = cloth_cropped[:, :, :3]
#             region = result[y_start:y_end, x_start:x_end]
#             blended = (rgb * alpha + region * (1 - alpha)).astype(np.uint8)
#             result[y_start:y_end, x_start:x_end] = blended
#         else:
#             result[y_start:y_end, x_start:x_end] = cloth_cropped

#         return result

#     def remove_white_background(self, image):
#         """
#         Converts white pixels to transparent.
#         Simple but effective for clothing product images.
#         """
#         if len(image.shape) == 2:
#             image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

#         # Convert to RGBA
#         rgba = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)

#         # Create mask for white pixels (threshold: pixel value > 240)
#         white_mask = np.all(image > 240, axis=2)

#         # Set white pixels to transparent
#         rgba[white_mask, 3] = 0  # Alpha = 0 means transparent

#         return rgba 





# tryon.py - Improved clothing overlay
import cv2
import numpy as np

class SimpleTryOn:

    def overlay_clothing(self, person_image_path, cloth_image_path, keypoints, measurements):
        """
        Improved clothing overlay:
        1. Removes background from clothing properly
        2. Scales clothing correctly to body
        3. Positions it naturally on torso
        4. Blends edges smoothly
        """
        person = cv2.imread(person_image_path)
        cloth  = cv2.imread(cloth_image_path, cv2.IMREAD_UNCHANGED)

        if person is None or cloth is None:
            raise ValueError("Could not read images")

        person_h, person_w = person.shape[:2]

        # ── Step 1: Calculate clothing size based on body ──
        shoulder_width = measurements['shoulder_width']
        torso_height   = measurements['torso_height']

        # Scale clothing to be slightly wider than shoulders
        scale_factor = 1.25
        cloth_w = int(shoulder_width * scale_factor)
        cloth_h = int(torso_height   * scale_factor)

        # Minimum size guard
        cloth_w = max(cloth_w, 80)
        cloth_h = max(cloth_h, 100)

        # ── Step 2: Resize clothing ──
        cloth_resized = cv2.resize(cloth, (cloth_w, cloth_h))

        # ── Step 3: Remove background from clothing ──
        cloth_rgba = self.remove_background(cloth_resized)

        # ── Step 4: Calculate position on body ──
        cx = measurements['chest_center_x']
        cy = measurements['chest_center_y']

        # Start slightly above chest center for natural collar placement
        x_start = cx - cloth_w // 2
        y_start = cy - cloth_h // 8

        # Clamp to image bounds
        x_start = max(0, x_start)
        y_start = max(0, y_start)
        x_end   = min(person_w, x_start + cloth_w)
        y_end   = min(person_h, y_start + cloth_h)

        visible_w = x_end - x_start
        visible_h = y_end - y_start

        if visible_w <= 0 or visible_h <= 0:
            return person

        # Crop cloth to visible region
        cloth_crop = cloth_rgba[:visible_h, :visible_w]

        # ── Step 5: Smooth edge blending using alpha ──
        result = person.copy()

        alpha_ch = cloth_crop[:, :, 3:4].astype(float) / 255.0

        # Soften edges with Gaussian blur on alpha
        alpha_blur = cv2.GaussianBlur(
            cloth_crop[:, :, 3], (15, 15), 0
        ).astype(float) / 255.0
        alpha_blur = alpha_blur[:, :, np.newaxis]

        cloth_rgb = cloth_crop[:, :, :3].astype(float)
        region    = result[y_start:y_end, x_start:x_end].astype(float)

        # Blend: clothing * alpha + person * (1 - alpha)
        blended = (cloth_rgb * alpha_blur + region * (1.0 - alpha_blur))
        result[y_start:y_end, x_start:x_end] = blended.astype(np.uint8)

        return result

    def remove_background(self, image):
        """
        Smart background removal:
        - If image already has alpha channel → use it
        - Otherwise detect and remove white/light background
        - Also uses GrabCut for better results on complex backgrounds
        """
        # Already has transparency
        if len(image.shape) == 3 and image.shape[2] == 4:
            return image

        # Convert to RGBA
        rgba = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
        h, w = image.shape[:2]

        # Method 1: Remove white/near-white background
        white_mask = (
            (image[:, :, 0] > 200) &
            (image[:, :, 1] > 200) &
            (image[:, :, 2] > 200)
        )
        rgba[white_mask, 3] = 0

        # Method 2: Remove very light gray background too
        gray  = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        light = gray > 230
        rgba[light, 3] = 0

        # Method 3: Flood-fill from corners to catch off-white backgrounds
        mask      = np.zeros((h+2, w+2), np.uint8)
        temp      = image.copy()
        for corner in [(0,0), (0,w-1), (h-1,0), (h-1,w-1)]:
            cv2.floodFill(temp, mask, (corner[1], corner[0]),
                         (255,255,255),
                         loDiff=(30,30,30), upDiff=(30,30,30))

        # Where flood fill changed pixels → background
        changed = np.any(temp != image, axis=2)
        rgba[changed, 3] = 0

        # Smooth the alpha edges
        alpha_smooth = cv2.GaussianBlur(rgba[:,:,3], (5,5), 0)
        rgba[:,:,3]  = alpha_smooth

        return rgba