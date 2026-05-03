# # app.py
# # This is your main server — it receives images from the browser
# # and returns the try-on result

# from flask import Flask, request, jsonify, send_file
# from flask_cors import CORS  # Allows React to talk to Flask
# import os
# import uuid
# import cv2

# from pose_detector import PoseDetector
# from tryon import SimpleTryOn

# app = Flask(__name__)
# CORS(app)  # Allow requests from React (running on different port)

# # Folder to save uploaded images
# UPLOAD_FOLDER = 'uploads'
# os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# # Initialize AI modules
# pose_detector = PoseDetector()
# tryon_engine = SimpleTryOn()

# @app.route('/health', methods=['GET'])
# def health():
#     """Simple check to make sure server is running"""
#     return jsonify({'status': 'ok', 'message': 'Virtual Try-On server is running!'})


# @app.route('/upload-person', methods=['POST'])
# def upload_person():
#     """
#     Receives the person's photo from the browser.
#     Returns: detected pose keypoints
#     """
#     if 'image' not in request.files:
#         return jsonify({'error': 'No image provided'}), 400

#     file = request.files['image']

#     # Save with a unique name to avoid conflicts
#     filename = f"{uuid.uuid4()}.jpg"
#     filepath = os.path.join(UPLOAD_FOLDER, filename)
#     file.save(filepath)

#     # Detect body pose
#     keypoints, annotated = pose_detector.detect_pose(filepath)
#     measurements = pose_detector.get_body_measurements(keypoints)

#     if not keypoints:
#         return jsonify({'error': 'Could not detect a person. Please use a clear full-body photo.'}), 400

#     # Save annotated image for debugging
#     annotated_path = os.path.join(UPLOAD_FOLDER, f"pose_{filename}")
#     cv2.imwrite(annotated_path, annotated)

#     return jsonify({
#         'success': True,
#         'person_image': filename,
#         'keypoints': {k: list(v) for k, v in keypoints.items()},
#         'measurements': measurements
#     })


# @app.route('/try-on', methods=['POST'])
# def try_on():
#     """
#     Receives person filename + clothing filename,
#     returns the final try-on result image.
#     """
#     data = request.json
#     person_filename = data.get('person_image')
#     cloth_filename = data.get('cloth_image')

#     # Validate inputs
#     person_path = os.path.join(UPLOAD_FOLDER, person_filename)
#     cloth_path = os.path.join('static', 'clothes', cloth_filename)

#     if not os.path.exists(person_path):
#         return jsonify({'error': 'Person image not found'}), 404
#     if not os.path.exists(cloth_path):
#         return jsonify({'error': 'Clothing image not found'}), 404

#     # Re-detect pose
#     keypoints, _ = pose_detector.detect_pose(person_path)
#     measurements = pose_detector.get_body_measurements(keypoints)

#     # Apply try-on
#     result = tryon_engine.overlay_clothing(person_path, cloth_path, keypoints, measurements)

#     # Save result
#     result_filename = f"result_{uuid.uuid4()}.jpg"
#     result_path = os.path.join(UPLOAD_FOLDER, result_filename)
#     cv2.imwrite(result_path, result)

#     return jsonify({
#         'success': True,
#         'result_image': result_filename
#     })


# @app.route('/image/<filename>', methods=['GET'])
# def get_image(filename):
#     """Serve an image file to the browser"""
#     filepath = os.path.join(UPLOAD_FOLDER, filename)
#     return send_file(filepath, mimetype='image/jpeg')


# if __name__ == '__main__':
#     print("Starting Virtual Try-On server...")
#     app.run(debug=True, port=5000)


# app.py - Fixed path to your actual folder structure
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import os, uuid, cv2

from pose_detector import PoseDetector
from tryon import SimpleTryOn

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ✅ CORRECT path — your clothes are directly in static/clothes/
CLOTHES_BASE = os.path.join('static', 'clothes')

pose_detector = PoseDetector()
tryon_engine  = SimpleTryOn()


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})


@app.route('/clothes-list', methods=['GET'])
def clothes_list():
    """Reads your 6 folders and returns clothing items to frontend"""
    folder_config = {
        'black_hoodie':  {'name': 'Black Hoodie',  'emoji': '🧥'},
        'blue_tshirt':   {'name': 'Blue T-Shirt',  'emoji': '👕'},
        'red_dress':     {'name': 'Red Dress',      'emoji': '👗'},
        'striped_top':   {'name': 'Striped Top',    'emoji': '👚'},
        'white_shirt':   {'name': 'White Shirt',    'emoji': '👔'},
        'yellow_jacket': {'name': 'Yellow Jacket',  'emoji': '🧥'},
    }

    clothes = []
    item_id = 1

    for folder_name, config in folder_config.items():
        folder_path = os.path.join(CLOTHES_BASE, folder_name)
        print(f"Checking: {folder_path} → exists: {os.path.exists(folder_path)}")

        if os.path.exists(folder_path):
            files = [f for f in os.listdir(folder_path)
                     if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]
            if files:
                clothes.append({
                    'id':       item_id,
                    'name':     config['name'],
                    'emoji':    config['emoji'],
                    'folder':   folder_name,
                    'filename': files[0],
                })
                item_id += 1
                print(f"  ✓ Added {folder_name} → {files[0]}")

    return jsonify({'success': True, 'clothes': clothes})


@app.route('/upload-person', methods=['POST'])
def upload_person():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400

    file     = request.files['image']
    filename = f"{uuid.uuid4()}.jpg"
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    keypoints, annotated = pose_detector.detect_pose(filepath)
    measurements         = pose_detector.get_body_measurements(keypoints)

    if not keypoints:
        return jsonify({'error': 'Could not detect person. Use a clear full-body photo.'}), 400

    cv2.imwrite(os.path.join(UPLOAD_FOLDER, f"pose_{filename}"), annotated)

    return jsonify({
        'success':      True,
        'person_image': filename,
        'keypoints':    {k: list(v) for k, v in keypoints.items()},
        'measurements': measurements
    })


@app.route('/try-on', methods=['POST'])
def try_on():
    data            = request.json
    person_filename = data.get('person_image')
    folder          = data.get('folder')
    cloth_filename  = data.get('filename')

    person_path = os.path.join(UPLOAD_FOLDER, person_filename)
    cloth_path  = os.path.join(CLOTHES_BASE, folder, cloth_filename)

    print(f"Person: {person_path} → exists: {os.path.exists(person_path)}")
    print(f"Cloth:  {cloth_path}  → exists: {os.path.exists(cloth_path)}")

    if not os.path.exists(person_path):
        return jsonify({'error': 'Person image not found'}), 404
    if not os.path.exists(cloth_path):
        return jsonify({'error': f'Cloth not found: {cloth_path}'}), 404

    keypoints, _  = pose_detector.detect_pose(person_path)
    measurements  = pose_detector.get_body_measurements(keypoints)

    if not measurements:
        return jsonify({'error': 'Body not detected. Use a clearer photo.'}), 400

    result          = tryon_engine.overlay_clothing(person_path, cloth_path, keypoints, measurements)
    result_filename = f"result_{uuid.uuid4()}.jpg"
    cv2.imwrite(os.path.join(UPLOAD_FOLDER, result_filename), result)

    return jsonify({'success': True, 'result_image': result_filename})


@app.route('/image/<filename>', methods=['GET'])
def get_image(filename):
    return send_file(os.path.join(UPLOAD_FOLDER, filename), mimetype='image/jpeg')


if __name__ == '__main__':
    print("Starting Virtual Try-On server...")
    app.run(debug=True, port=5000)