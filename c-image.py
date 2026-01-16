import os
import yaml

dataset_path = "/Users/organix-itm4/Desktop/dataset/car"
data_yaml_path = os.path.join(dataset_path, "data.yaml")

with open(data_yaml_path, "r") as f:
    data = yaml.safe_load(f)
class_names = data.get("names", [])  

if not class_names:
    print("Warning: class names not found in data.yaml. Using default Class_0, Class_1...")
    class_names = []


splits = ["train", "valid", "test"]


total_images = 0
images_per_split = {}
total_boxes = 0
class_counts = {}

for split in splits:
    images_path = os.path.join(dataset_path, split, "images")
    labels_path = os.path.join(dataset_path, split, "labels")
 
    image_files = os.listdir(images_path)
    images_per_split[split] = len(image_files)
    total_images += len(image_files)
    
 
    for label_file in os.listdir(labels_path):
        label_file_path = os.path.join(labels_path, label_file)
        with open(label_file_path, "r") as f:
            lines = f.readlines()
            total_boxes += len(lines)
            for line in lines:
                class_id = int(line.split()[0])
                class_counts[class_id] = class_counts.get(class_id, 0) + 1

id_to_name = {}
for cid in class_counts.keys():
    if cid < len(class_names):
        id_to_name[cid] = class_names[cid]
    else:
        id_to_name[cid] = f"Class_{cid}"

print(f"{'Total images'.ljust(20)} | {str(total_images).rjust(6)}")
for split in splits:
    print(f"{('Images in ' + split).ljust(20)} | {str(images_per_split[split]).rjust(6)}")
print(f"{'Total bounding boxes'.ljust(20)} | {str(total_boxes).rjust(6)}")
print("-"*30)

print(f"{'Class Name'.ljust(20)} | {' Boxes'}")
for class_id, count in sorted(class_counts.items()):
    print(f"{id_to_name[class_id].ljust(20)} | {str(count).rjust(6)}")
