from __future__ import annotations

import cv2
import numpy as np

from .detector import Detection

#pom fja proverava da li se dva boxa prekpapaju
def _boxes_touch(a, b, gap: int) -> bool:
    return (a[0] - gap <= b[2] and
            b[0] - gap <= a[2] and
            a[1] - gap <= b[3] and
            b[1] - gap <= a[3])

#spajanje detekcija koje imaju istu klasu i koje se malo preklapaju i mogu biti isti odevni predmet
def merge_same_items(image_shape, dets: list[Detection], masks: list, gap_ratio: float = 0.01):
    n = len(dets)

    if n < 2:
        return dets, masks

    h, w = image_shape[:2]
    gap = max(2, int(gap_ratio * max(h, w)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap + 1, 2 * gap + 1))

    parent = list(range(n))

    #pronalazi broj grupe kojoj pripada detekcij
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    cache: dict[int, np.ndarray] = {}

    def dilated(i):
        if i not in cache:
            cache[i] = cv2.dilate(masks[i].astype(np.uint8), kernel) > 0
        return cache[i]

    for i in range(n):
        for j in range(i + 1, n):

            if dets[i].label != dets[j].label:
                continue

            both_have_masks = masks[i] is not None and masks[j] is not None

            if not _boxes_touch(dets[i].box, dets[j].box, gap if both_have_masks else 0):
                continue

            if not both_have_masks or np.any(dilated(i) & masks[j]):
                parent[find(j)] = find(i)

    groups = {}
    for i in range(n):
        main_item = find(i)
        if main_item not in groups:
            groups[main_item] = []
        groups[main_item].append(i)

    merged_dets = []
    merged_masks = []

    for dets_ids in groups.values():
        group_detections = [dets[i] for i in dets_ids]
        best = max(group_detections, key=lambda d: d.conf)

        box = (min(d.box[0] for d in group_detections),
               min(d.box[1] for d in group_detections),
               max(d.box[2] for d in group_detections),
               max(d.box[3] for d in group_detections))

        detection = Detection(best.label, best.group, best.conf, box, parts=sum(d.parts for d in group_detections))

        if masks[dets_ids[0]] is None:
            mask = None
        else:
            mask = np.logical_or.reduce([masks[i] for i in dets_ids])
            if len(dets_ids) > 1:  #u novoj maski se popuni sitan razmak ako se spaja vise detekcija
                mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0

        merged_dets.append(detection)
        merged_masks.append(mask)

    index_order = sorted(range(len(merged_dets)), key=lambda i: merged_dets[i].conf, reverse=True)
    sorted_dets = [merged_dets[i] for i in index_order]
    sorted_masks = [merged_masks[i] for i in index_order]

    return sorted_dets, sorted_masks

#izbacuje detekcije koje su vecim delom unutar neke druge detekcije (npr rukav)
def remove_contained_parts(dets, masks, threshold: float = 0.8):
    index_order = sorted(range(len(dets)), key=lambda i: masks[i].sum(), reverse=True)

    keep = []
    for i in index_order:
        area = max(1, masks[i].sum())
        inside = any((masks[i] & masks[k]).sum() / area > threshold for k in keep)
        if not inside:
            keep.append(i)

    keep.sort(key=lambda i: dets[i].conf, reverse=True)
    filtered_dets = [dets[i] for i in keep]
    filtered_masks = [masks[i] for i in keep]

    return filtered_dets, filtered_masks

#proverava da li su delovi koji pripadaju istoj klasi dovoljno blizu da budu isti komad
def are_two_halves(first, second):
    if first.label != second.label:
        return False

    left1, top1, right1, bottom1 = first.box
    left2, top2, right2, bottom2 = second.box

    common_height = min(bottom1, bottom2) - max(top1, top2)
    space_between = max(left1, left2) - min(right1, right2)
    smaller_height = min(bottom1 - top1, bottom2 - top2)
    smaller_width = min(right1 - left1, right2 - left2)

    same_level = common_height > 0.7 * smaller_height
    close = space_between < 0.6 * smaller_width
    return same_level and close

#pravi novu detekciju od 2 koje su blizu a predstavljaju isti komad i odvojene su
def join_two(first, second):
    left1, top1, right1, bottom1 = first.box
    left2, top2, right2, bottom2 = second.box
    big_box = (min(left1, left2),
               min(top1, top2),
               max(right1, right2),
               max(bottom1, bottom2))

    return Detection(first.label, first.group, max(first.conf, second.conf), big_box, parts=first.parts + second.parts)

def merge_split_items(dets, masks):
    new_dets = []
    new_masks = []

    for det, mask in zip(dets, masks):
        found = False

        for i in range(len(new_dets)):
            if are_two_halves(new_dets[i], det):
                new_dets[i] = join_two(new_dets[i], det)
                new_masks[i] = np.logical_or(new_masks[i], mask)
                found = True
                break

        if not found:
            new_dets.append(det)
            new_masks.append(mask)

    return new_dets, new_masks

def clean_detections(image_shape, dets, masks, gap_ratio: float = 0.01):
    dets, masks = merge_same_items(image_shape, dets, masks, gap_ratio=gap_ratio)
    if any(m is None for m in masks):   # bez SAM 2 nema maski za ostale korake
        return dets, masks
    dets, masks = remove_contained_parts(dets, masks)
    return merge_split_items(dets, masks)