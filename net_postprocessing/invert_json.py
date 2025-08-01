import json
import os

def invert_annotation(path_json) -> dict:
    with open(path_json, 'r', encoding='utf-8') as f:
        coco_data = json.load(f)

    mirrored_coco_data = coco_data.copy()
    mirrored_coco_data['annotations'] = []

    for img in mirrored_coco_data['images']:
        img['file_name'] = img['file_name'].replace("_inv", "")
        img['img_url'] = img['img_url'].replace("_inv", "")

        image_width = img['width']
        image_height = img['height']

    mirrored_coco_data['annotations'] = []

    # Processa ogni annotazione
    for annotation in coco_data['annotations']:
        bbox = annotation['bbox']  # [x, y, width, height]

        x_original = bbox[0]
        y_original = bbox[1]
        width_original = bbox[2]
        height_original = bbox[3]

        x_mirrored = image_width - x_original - width_original

        mirrored_bbox = [x_mirrored, y_original, width_original, height_original]

        mirrored_annotation = annotation.copy()
        mirrored_annotation['bbox'] = mirrored_bbox

        mirrored_coco_data['annotations'].append(mirrored_annotation)


    return mirrored_coco_data

    



if __name__ == "__main__":
    print("Invert annotation file")

    TEST_PATH_JSON = "data\pap_files\GortinaVcolonna\GortinaVcolonna Facsimile_inv\predictions.json"
    OUT_DIR = "data/test_out"

    inv_annotations = invert_annotation(TEST_PATH_JSON)

    with open(os.path.join(OUT_DIR, "out.json"), 'w', encoding='utf-8') as f:
        json.dump(inv_annotations, f, indent=4)

