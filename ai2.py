import cv2
import os

input_folder = "/Users/organix-itm4/Desktop/dataset/test/images"
output_image_folder = "train11"
output_label_folder = "train11_labels"

os.makedirs(output_image_folder, exist_ok=True)
os.makedirs(output_label_folder, exist_ok=True)

valid_ext = [".jpg", ".jpeg", ".png"]

for filename in os.listdir(input_folder):
    if not any(filename.lower().endswith(ext) for ext in valid_ext):
        continue

    image_path = os.path.join(input_folder, filename)
    image = cv2.imread(image_path)

    if image is None:
        print("❌ Could not load:", image_path)
        continue

    height, width, _ = image.shape
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    lower_red1 = (0, 120, 70)
    upper_red1 = (10, 255, 255)
    lower_red2 = (170, 120, 70)
    upper_red2 = (180, 255, 255)
    mask_red = cv2.inRange(hsv, lower_red1, upper_red1) + cv2.inRange(hsv, lower_red2, upper_red2)

    lower_green = (35, 80, 80)
    upper_green = (85, 255, 255)
    mask_green = cv2.inRange(hsv, lower_green, upper_green)

    lower_yellow = (20, 80, 80)
    upper_yellow = (35, 255, 255)
    mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)

    mask = mask_red + mask_green + mask_yellow

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    valid_contours = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        aspect_ratio = w / float(h)

        if area > 500 and 0.5 < aspect_ratio < 1.5:
            valid_contours.append(cnt)

    print(f"Image: {filename} → {len(valid_contours)} apples detected.")

    label_filename = filename.rsplit(".", 1)[0] + ".txt"
    label_path = os.path.join(output_label_folder, label_filename)

    with open(label_path, "w") as f:
        for cnt in valid_contours:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            x_center = (x + w / 2) / width
            y_center = (y + h / 2) / height
            w_norm = w / width
            h_norm = h / height
            f.write(f"0 {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")

    output_image_path = os.path.join(output_image_folder, filename)
    cv2.imwrite(output_image_path, image)

print("✅ All images processed successfully!")
print("📂 Output images saved in: train1/")
print("📂 YOLO labels saved in: train1_labels/")
