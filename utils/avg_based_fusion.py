import argparse
import json
import os.path

import torch
import torchvision

from tqdm import tqdm

score_threshold = 0.05
iou_threshold = 0.5
min_voters = 1

OOM = False # If IoU computation requres too much memory, compute it on windows...

def add_items_to_group(items, groups):
    """
    Add list of items to groups,
    If there are no groups that match with the items, create a new group and put those item in this new group
    If there is only one matching group, add all these items to this group
    If there is more than one matching group, add all these items to the first group, then move items from
                other matching groups to this first group
    """
    reference_group = {}
    for g_id, group in enumerate(groups):
        for fragment_id in items:
            if fragment_id in group and g_id not in reference_group:
                reference_group[g_id] = group

    if len(reference_group) > 0:
        reference_ids = list(reference_group.keys())
        for fragment_id in items:
            reference_group[reference_ids[0]].add(fragment_id)
        for g_id in reference_ids[1:]:
            for fragment_id in reference_group[g_id]:
                reference_group[reference_ids[0]].add(fragment_id)
            del groups[g_id]
    else:
        groups.append(set(items))

def fuse_annotations(prediction_files, iou_threshold=0.7, iou_sameclass_threshold=0.25, score_threshold=0.05, min_voters=1, stard_id=0, all_same=True):
    """
    Merges in a single JSON all annotations in all files in prediction_files list

    params:
      - prediction_files: list of all JSON path to marge
      - iou_threshold: tharshold to consider two annotations to be overlapped
      - score_threshold: only annotation with a scor hoigher will be saved in the final file
      - all_same: if true, the images are considered as the same and only 1 id_image will be considered
                    The last file in the prediction_files list is the one selected for id and image info
    """
    all_predictions = {}
    for idx, prediction_file in enumerate(prediction_files):
        with open(prediction_file, "r", encoding="utf-8") as f:
            predictions = json.load(f)
        for annotation in predictions['annotations']:
            all_predictions.setdefault(annotation['image_id'], {}).setdefault(idx, []).append(annotation)
    
    out_json = predictions.copy()

    if all_same:
        same_predictions = {}
        img_id = out_json["images"][0]["id"]
        for image_id, anns_dic in all_predictions.items():
            if not img_id:
                img_id = image_id
            for _, anns in anns_dic.items():
                for annotation in anns:
                    annotation['image_id'] = img_id
                    same_predictions.setdefault(img_id, {}).setdefault(0, []).append(annotation)
        all_predictions = same_predictions


    preds = {}
    for image in all_predictions:
        preds.setdefault(image, {})
        boxes, labels, scores = [], [], []
        for f_id, annotations in all_predictions[image].items():
            preds[image].setdefault(f_id, {})
            for annotation in annotations:
                if annotation['score'] < score_threshold:
                    continue
                box = annotation['bbox']
                box[2] = box[0] + box[2]
                box[3] = box[1] + box[3]
                boxes.append(box)
                labels.append(annotation['category_id'])
                scores.append(annotation['score'])

        preds[image]['boxes'] = torch.Tensor(boxes)
        preds[image]['labels'] = torch.Tensor(labels)
        preds[image]['scores'] = torch.Tensor(scores)

    output_annotations = []

    for image in preds:
        boxes_1 = preds[image]['boxes']
        boxes_2 = preds[image]['boxes']

        # if OOM:
        #     # save boxes
        #     torch.save(boxes_1, os.path.join("OOM","boxes.pt"))

        #     # load IOU
        #     iou = torch.load(os.path.join("OOM","iou_Tensor.pt"), weights_only=True)
        #     os.remove(os.path.join("OOM","iou_Tensor.pt"))
        # else:
        # compute the IoU between the two sets of bounding boxes
        iou = torchvision.ops.box_iou(boxes_1, boxes_2)

        # find the indices of the overlapping bounding boxes
        overlapping_indices = torch.where(iou > iou_threshold)

        groups = []
        for indicate_1, indicate_2 in zip(overlapping_indices[0], overlapping_indices[1]):
            add_items_to_group([indicate_1.item(), indicate_2.item()], groups)
        
        group_filtered = [x for x in groups if len(x) >= min_voters]
        im_boxes, im_labels, im_scores = [], [], []
        for ids in group_filtered:
            sample_ids = torch.tensor(list(ids))
            boxes = preds[image]['boxes'][sample_ids]
            labels = preds[image]['labels'][sample_ids]
            scores = preds[image]['scores'][sample_ids]
            label_ids, label_counts = torch.unique(labels, return_counts=True)

            label = label_ids[torch.argmax(label_counts)]
            selected_ids = labels == label
            boxes = boxes[selected_ids]
            scores = scores[selected_ids]

            box = boxes.mean(dim=0)
            score = scores.mean()

            im_boxes.append(box)
            im_labels.append(label)
            im_scores.append(score)

        im_boxes = torch.stack(im_boxes)
        im_labels = torch.stack(im_labels)
        im_scores = torch.stack(im_scores)

        # Overlapping same class
        if len(im_boxes) > 2:
            boxes_1 = im_boxes
            boxes_2 = im_boxes
            iou = torchvision.ops.box_iou(boxes_1, boxes_2)
            overlapping_indices = torch.where(iou > iou_sameclass_threshold)
            groups = []
            for indicate_1, indicate_2 in zip(overlapping_indices[0], overlapping_indices[1]):
                add_items_to_group([indicate_1.item(), indicate_2.item()], groups)
            group_filtered = [x for x in groups if len(x) >= min_voters]

            def_im_boxes, def_im_labels, def_im_scores = [], [], []
            for ids in group_filtered:
                sample_ids = torch.tensor(list(ids))
                boxes = im_boxes[sample_ids]
                labels = im_labels[sample_ids]
                scores = im_scores[sample_ids]
                label_ids, label_counts = torch.unique(labels, return_counts=True)

                label = label_ids[torch.argmax(label_counts)]
                selected_ids = labels == label
                selected_boxes = boxes[selected_ids]
                selected_scores = scores[selected_ids]

                box = selected_boxes.mean(dim=0)
                score = selected_scores.mean()

                def_im_boxes.append(box)
                def_im_labels.append(label)
                def_im_scores.append(score)

                selected_ids = torch.logical_not(selected_ids)

                selected_boxes = boxes[selected_ids]
                selected_labels = labels[selected_ids]
                selected_scores = scores[selected_ids]

                for box, label, score in zip(selected_boxes, selected_labels, selected_scores):
                    def_im_boxes.append(box)
                    def_im_labels.append(label)
                    def_im_scores.append(score)
        else:
            def_im_boxes = im_boxes
            def_im_labels = im_labels
            def_im_scores = im_scores


        for box, label, score in zip(def_im_boxes, def_im_labels, def_im_scores):
            box_np = box.numpy().astype(float)
            annotation = {
                'id': stard_id,
                'image_id': image,
                'category_id': label.item(),
                'bbox': [round(box_np[0]), round(box_np[1]), round(box_np[2] - box_np[0]), round(box_np[3] - box_np[1])],
                'area':  round(box_np[2] - box_np[0]) * round(box_np[3] - box_np[1]),
                'score': float(score.item())
            }
            output_annotations.append(annotation)
            stard_id += 1
    
    out_json["annotations"] = output_annotations

    return out_json

def standardize_image_id(prediction_files, image_id=None):
    """
    Merges in a single JSON all annotations in all files in prediction_files list

    params:
      - prediction_files: list of all JSON path to marge
      - iou_threshold: tharshold to consider two annotations to be overlapped
      - score_threshold: only annotation with a scor hoigher will be saved in the final file
    """



if __name__ == '__main__':
    img_out_dir = "data/test_out"

    prediction_filse = ["data\pap_files\GortinaVcolonna\GortinaVcolonna Facsimile\predictions.json",
                        "data/test_out/inverted.json" ]


        
    if len(prediction_filse) > 0:
        annotations = fuse_annotations(prediction_filse, None)

        #with open(os.path.join("assets/base_prediction.json")) as f:
        with open(prediction_filse[0]) as f:
            json_output = json.load(f)

        json_output['annotations'] = annotations
        with open(os.path.join(img_out_dir, "predictions.json"), "w") as outfile:
            json.dump(json_output, outfile, indent=4)
