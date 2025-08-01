from synthetic_doc_gen.doc_generator import SyDocGen, create_COCO_json
import os
import shutil
import json
from tqdm import tqdm
import config as C


img_to_generate = 250
out_folder = "gen_images"

FRAW_ANN = False        # if True generates images with bounding-boxes 
img_ext = ".jpg"

min_col=1
max_col=2
min_rgrp=1
max_rgrp=3
padding_TB_min=50
padding_LR_min=30
padding_TB_max=100
padding_LR_max=150
column_space=100
rgrp_space=150
var_col_rgrp_space=0.5
h_character_space=5
v_character_space=20
var_space_perc=.2
mean_height_char=[25, 50, 75, 100]
var_pos_char=0.1
var_size_char=0.1
elastic_dist_min_alpha=20
elastic_dist_max_alpha=30
elastic_dist_min_sigma=2
elastic_dist_max_sigma=4
rotation_degree = 10
min_doc_height=2000
min_doc_width=1500
max_perc=.3
seed=42


def add_noise(img, generator):
        # horizzontal lines
        img = generator.add_horizontal_black_lines_noise(img,
                num_lines = 3,
                min_thickness = 3,
                max_thickness = 6,
                min_line_length_ratio = 0.9, # Minimum ratio of image width for line length
                max_line_length_ratio = 1.0, # Maximum ratio of image width for line length
        )

        # vertical lines
        img = generator.add_vertical_black_lines_noise(img,
                num_lines = 2,
                min_thickness = 8,
                max_thickness = 15,
                min_line_length_ratio = 0.1, # Minimum ratio of image width for line length
                max_line_length_ratio = 0.5, # Maximum ratio of image width for line length
        )

        # random black spots
        img = generator.add_random_black_spots_noise(
                img,
                num_spots= 20,
                min_radius = 5,
                max_radius = 20
        )

        # salt and pepper
        img = generator.add_or_salt_or_pepper(img, probability=0.05, color=(255,255,255,255))
        img = generator.add_or_salt_or_pepper(img, probability=0.001, color=(0,0,0,255))

        return img





if os.path.exists(out_folder):
    shutil.rmtree(out_folder)
os.makedirs(os.path.join(out_folder, "images"), exist_ok=True)
os.makedirs(os.path.join(out_folder, "jsons"), exist_ok=True)


generator = SyDocGen(C.ALPHABET_FOLDER, min_col=min_col,max_col=max_col,min_rgrp=min_rgrp,max_rgrp=max_rgrp,padding_TB_min=padding_TB_min,padding_LR_min=padding_LR_min,padding_TB_max=padding_TB_max,padding_LR_max=padding_LR_max,column_space=column_space,rgrp_space=rgrp_space,var_col_rgrp_space=var_col_rgrp_space,h_character_space=h_character_space,v_character_space=v_character_space,var_space_perc=var_space_perc,min_doc_height=min_doc_height,min_doc_width=min_doc_width,max_perc=max_perc,seed=seed, mean_height_char=mean_height_char, var_pos_char=var_pos_char,var_size_char=var_size_char, elastic_dist_min_alpha=elastic_dist_min_alpha,elastic_dist_max_alpha=elastic_dist_max_alpha,elastic_dist_min_sigma=elastic_dist_min_sigma,elastic_dist_max_sigma=elastic_dist_max_sigma, rotation_degree=rotation_degree)


all_imgs = {}
all_annotations = {}

for img_id in tqdm(range(img_to_generate)):
        imgs = {}
        annotations = {}

        img, text_areas, annotation_chars = generator.generate_doc(box_padding=5, draw_ann=FRAW_ANN)

        ### ADD NOISE 
        img = add_noise(img, generator)

        name = f"{str(img_id).zfill(len(str(img_to_generate)))}"
        img_name = f"{name}{img_ext}"
        json_name = f"{name}.json"
        img_path = "/".join([out_folder, "images", img_name])
        json_path = "/".join([out_folder, "jsons", json_name])

        categories = generator.get_categories()
        
        im = {
        "id": img_id,
        "file_name": img_name,
        "img_url": "/".join(["images", img_name]),
        "height": img.size[1],
        "width": img.size[0],
        "license": 0
        }
        
        imgs[img_id] = im
        annotations[img_id] = annotation_chars
        # general info
        all_imgs[img_id] = im
        all_annotations[img_id] = annotation_chars

        coco = create_COCO_json(imgs, categories, annotations, lincenses=None)


        ## Save
        img = img.convert("RGB")
        img.save(img_path)
        with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(coco, f, ensure_ascii=False, indent=4)


coco = create_COCO_json(all_imgs, categories, all_annotations, lincenses=None)
with open("/".join([out_folder, "data.json"]), 'w', encoding='utf-8') as f:
        json.dump(coco, f, ensure_ascii=False, indent=4)

print("Done!")