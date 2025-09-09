#This code was created with the assistance of OpenAI’s ChatGPT. It gives the user to opportunity to use negative points in addition to boxes, however, this was not done in the study.


import cv2
import numpy as np
import rasterio
import shapely.geometry
import fiona
import rasterio.features
import os
import sys
import matplotlib.pyplot as plt

# === Prepare SAM & system ===
sys.path.append("path/to/segment-anything")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from segment_anything import SamPredictor, sam_model_registry

# === Load image ===
image_path = "path/to/your_image.tif"
with rasterio.open(image_path) as src:
    img_stack = np.stack([src.read(4), src.read(3), src.read(2)], axis=-1)
    transform = src.transform
    crs = src.crs

def stretch_contrast_percentile(image, low=1, high=99):
    stretched = np.zeros_like(image, dtype=np.uint8)
    for i in range(3):
        band = image[..., i].astype(np.float32)
        p_low = np.percentile(band, low)
        p_high = np.percentile(band, high)
        if p_high - p_low < 1:
            stretched[..., i] = np.clip(band, 0, 255).astype(np.uint8)
        else:
            norm = (band - p_low) / (p_high - p_low)
            norm = np.clip(norm, 0, 1)
            stretched[..., i] = (norm * 255).astype(np.uint8)
    return stretched

def adjust_gamma(image, gamma=1.1):
    invGamma = 1.0 / gamma
    table = np.array([(i / 255.0) ** invGamma * 255 for i in range(256)]).astype("uint8")
    return cv2.LUT(image, table)

# === Apply contrast + gamma correction ===
image_uint8 = stretch_contrast_percentile(img_stack)
image_uint8 = adjust_gamma(image_uint8, gamma=1.1)

# RGB → BGR for OpenCV
image_bgr = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2BGR)

# === Prepare SAM ===
print("📦 Loading SAM model...")
sam_checkpoint_path = "path/to/sam_vit_h_4b8939.pth"
sam = sam_model_registry["vit_h"](checkpoint=sam_checkpoint_path).to("cpu")
predictor = SamPredictor(sam)
predictor.set_image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))

# === Interactive: draw boxes + set negative points ===
print("🖱️ Left mouse: draw box | Right mouse: set negative points")
print("Press 'q' to quit")

boxes = []
neg_points = []
drawing = False
ix, iy = -1, -1
current_box = None
img_copy = image_bgr.copy()

def draw_callback(event, x, y, flags, param):
    global ix, iy, drawing, current_box, img_copy

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            img_copy[:] = image_bgr.copy()
            # Draw all existing boxes
            for b in boxes:
                cv2.rectangle(img_copy, (b[0], b[1]), (b[2], b[3]), (255, 0, 0), 2)
            # Draw current box
            cv2.rectangle(img_copy, (ix, iy), (x, y), (0, 255, 0), 2)
            for pt in neg_points:
                cv2.circle(img_copy, pt, 5, (0, 0, 255), -1)

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        current_box = [min(ix, x), min(iy, y), max(ix, x), max(iy, y)]
        boxes.append(current_box)
        print(f"✅ Box added: {current_box}")
        img_copy[:] = image_bgr.copy()
        for b in boxes:
            cv2.rectangle(img_copy, (b[0], b[1]), (b[2], b[3]), (255, 0, 0), 2)
        for pt in neg_points:
            cv2.circle(img_copy, pt, 5, (0, 0, 255), -1)

    elif event == cv2.EVENT_RBUTTONDOWN:
        neg_points.append((x, y))
        print(f"❌ Negative point set: ({x}, {y})")
        cv2.circle(img_copy, (x, y), 5, (0, 0, 255), -1)

cv2.namedWindow("Boxes + Points")
cv2.setMouseCallback("Boxes + Points", draw_callback)

while True:
    cv2.imshow("Boxes + Points", img_copy)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cv2.destroyAllWindows()

# === Segmentation with SAM for each box ===
print("🔍 Segmenting using drawn boxes...")
masks_from_boxes = []

for i, box in enumerate(boxes):
    input_box = np.array([box])
    if neg_points:
        input_points = np.array(neg_points)
        input_labels = np.array([0] * len(neg_points))
        masks, scores, _ = predictor.predict(
            box=input_box,
            point_coords=input_points,
            point_labels=input_labels,
            multimask_output=False
        )
    else:
        masks, scores, _ = predictor.predict(
            box=input_box,
            multimask_output=False
        )

    mask = masks[0]
    masks_from_boxes.append(mask)
    print(f"✅ Mask {i+1} created.")

# === Visualize masks ===
for i, mask in enumerate(masks_from_boxes):
    plt.figure(figsize=(10, 10))
    plt.imshow(image_uint8)
    plt.imshow(mask, alpha=0.5, cmap='jet')
    plt.title(f"Mask {i+1}")
    plt.axis('off')
    plt.show()

# === Helper function: masks → polygons
def mask_to_polygons(mask, transform):
    shapes = rasterio.features.shapes(mask.astype(np.uint8), transform=transform)
    return [shapely.geometry.shape(s) for s, v in shapes if v == 1]

# === 1. Shapefile for segmented masks ===
schema = {'geometry': 'Polygon', 'properties': {'id': 'int'}}
shapefile_path = "path/to/output/segmented_masks_from_boxes.shp"

with fiona.open(shapefile_path, 'w', driver='ESRI Shapefile', crs=crs, schema=schema) as shp:
    for i, mask in enumerate(masks_from_boxes):
        polys = mask_to_polygons(mask, transform)
        for poly in polys:
            shp.write({
                'geometry': shapely.geometry.mapping(poly),
                'properties': {'id': i}
            })

print(f"📦 Mask shapefile saved: {shapefile_path}")

# === 2. Shapefile for drawn boxes ===
box_schema = {'geometry': 'Polygon', 'properties': {'id': 'int'}}
box_shapefile_path = "path/to/output/boxes_prompts.shp"

with fiona.open(box_shapefile_path, 'w', driver='ESRI Shapefile', crs=crs, schema=box_schema) as shp:
    for i, box in enumerate(boxes):
        # Convert box to real-world coordinates
        x0, y0 = rasterio.transform.xy(transform, box[1], box[0])
        x1, y1 = rasterio.transform.xy(transform, box[3], box[2])
        box_geom = shapely.geometry.box(x0, y1, x1, y0)  # note Y axis!
        shp.write({
            'geometry': shapely.geometry.mapping(box_geom),
            'properties': {'id': i}
        })

print(f"📦 Box shapefile saved: {box_shapefile_path}")

