from ultralytics import YOLO
import cv2
import os
import urllib.request
import numpy as np

model_path = "best (2).pt"
output_folder = "output"
calories_dict = {
    "0": 95,
    "banana": 105,
    "grapes": 10,
}

os.makedirs(output_folder, exist_ok=True)
model = YOLO(model_path)

def load_image_from_url(url):
    resp = urllib.request.urlopen(url)
    img_array = np.asarray(bytearray(resp.read()), dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    return img

image_urls = [
    "https://www.diagnosisdiet.com/assets/images/7/fruit-og-jcnp4h14m2mh5t9.jpg",
]

for idx, url in enumerate(image_urls):
    img = load_image_from_url(url)
    if img is None:
        print(f"❌ Could not load image from {url}")
        continue
    
    results = model.predict(img, conf=0.25, save=False, show=False)
    
    total_calories = 0
    class_count = {}
    
    for r in results:
        for seg, cls_id, score in zip(r.masks.xy, r.boxes.cls, r.boxes.conf):
            cls_name = model.names[int(cls_id)]
            pts = seg.astype(int)
            cv2.polylines(img, [pts], isClosed=True, color=(0,255,0), thickness=2)
            cv2.putText(img, f"{cls_name}", tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
            total_calories += calories_dict.get(cls_name, 0)
            if cls_name not in class_count:
                class_count[cls_name] = 0
            class_count[cls_name] += 1
    
    output_image_path = os.path.join(output_folder, f"output_{idx+1}.jpg")
    cv2.imwrite(output_image_path, img)
    
    print(f"✅ Image {idx+1} processed. Total Calories = {total_calories}")
    print("Detected objects count:", class_count)

print("🚀 All images processed successfully!")
