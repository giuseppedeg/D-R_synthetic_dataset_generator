import os
import json
from net_postprocessing.invert_json import invert_annotation
from utils.avg_based_fusion import fuse_annotations
from utils.fileformat_handler import FFHandler




print("Invert annotations and Fuse in one PAP file")

OUT_DIR = "data/test_out"

IMG = "data\gortina\GortinaVcolonna Facsimile.png"

PREDICTION_FILES = ["data/pap_files/GortinaVcolonna/GortinaVcolonna Facsimile_inv/annotations.json",
                    "data/pap_files/GortinaVcolonna/GortinaVcolonna Facsimile/annotations.json" ] # Last file is the one selected for img info

INVERT_INDS = [0]  # position of json to invert in PREDICTION_FILES

# invert annotation ----------------------------------------------------------------
tmp_json_to_delete = []

for ind_to_inv in INVERT_INDS:
    json_to_invert = PREDICTION_FILES[ind_to_inv]

    inv_annotations = invert_annotation(json_to_invert)

    tmp_json_name = os.path.join(OUT_DIR, f"_tmp_0.json")
    i = 1
    while os.path.exists(tmp_json_name):
        tmp_json_name = os.path.join(OUT_DIR, f"_tmp_{i}.json")
        i += 1

    with open(tmp_json_name, 'w', encoding='utf-8') as f:
        json.dump(inv_annotations, f, indent=4, ensure_ascii=False)
    
    PREDICTION_FILES[ind_to_inv] = tmp_json_name
    tmp_json_to_delete.append(tmp_json_name)
    


# Fuse  ----------------------------------------------------------------------------
json_output = fuse_annotations(PREDICTION_FILES, score_threshold=0.5)

with open(os.path.join(OUT_DIR, "predictions.json"), "w", encoding="utf-8") as outfile:
    json.dump(json_output, outfile, indent=4, ensure_ascii=False)


# Create PAP -----------------------------------------------------------------------
        
h = FFHandler()
h.save_formattedfile(IMG,os.path.join(OUT_DIR, "predictions.json"),OUT_DIR)



# Clear TMP files ------------------------------------------------------------------
for tmp_f in tmp_json_to_delete:
    os.remove(tmp_f)


print("Done!")
