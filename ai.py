import cv2
import os

image_path = "apple4.jpg"  
output_label_file = "apple.txt"
output_image_file = "apple_box.jpg"
# ----------------------------

image = cv2.imread(image_path)
height, width, _ = image.shape

hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

lower_red1 = (0, 120, 70)
upper_red1 = (10, 255, 255)
lower_red2 = (170, 120, 70)
upper_red2 = (180, 255, 255)

mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
mask = mask1 + mask2

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

if contours:
    valid_contours = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        aspect_ratio = w / float(h)
        if area > 500 and 0.5 < aspect_ratio < 1.5: 
            valid_contours.append(cnt)

    print(f"{len(valid_contours)} valid apples detected.")

    with open(output_label_file, "w") as f:
        for idx, cnt in enumerate(valid_contours):
            x, y, w, h = cv2.boundingRect(cnt)

            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(image, str(idx+1), (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            x_center = (x + w/2) / width
            y_center = (y + h/2) / height
            w_norm = w / width
            h_norm = h / height

            f.write(f"0 {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")

    cv2.imwrite(output_image_file, image)

else:
    print("No apples detected in the image.")
