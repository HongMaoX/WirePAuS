import json
import numpy as np
from tqdm import tqdm
import argparse

threshold = [15.0, 10.0, 5.0]
test_file = "./exp/multi_pose/HTFFTDCN3/results.json"
ann_file = "./data/cities/test.json"
name_file = "./data/cities_hp/test.json"
dataset_name = "cities"
thresh = 0


id2name_dict = {}
with open(name_file,'r') as _nf:
    nf = json.load(_nf)
    id2name_dict = {
        n['id'] : n['file_name'] for n in nf['images']
    }

def TPFP(lines_dt, lines_gt, threshold):
    lines_dt = lines_dt.reshape(-1,2,2)[:,:,::-1]
    lines_gt = lines_gt.reshape(-1,2,2)[:,:,::-1]
    diff = ((lines_dt[:, None, :, None] - lines_gt[:, None]) ** 2).sum(-1)
    diff = np.minimum(
        diff[:, :, 0, 0] + diff[:, :, 1, 1], diff[:, :, 0, 1] + diff[:, :, 1, 0]
    )

    choice = np.argmin(diff,1)
    dist = np.min(diff,1)
    hit = np.zeros(len(lines_gt), np.bool_)
    tp = np.zeros(len(lines_dt), np.float_)
    fp = np.zeros(len(lines_dt),np.float_)

    for i in range(lines_dt.shape[0]):
        if dist[i] < threshold and not hit[choice[i]]:
            hit[choice[i]] = True
            tp[i] = 1
        else:
            fp[i] = 1
    return tp, fp

def AP(tp, fp):
    recall = tp
    precision = tp/np.maximum(tp+fp, 1e-9)

    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([0.0], precision, [0.0]))

    for i in range(precision.size - 1, 0, -1):
        precision[i - 1] = max(precision[i - 1], precision[i])
    i = np.where(recall[1:] != recall[:-1])[0]

    ap = np.sum((recall[i + 1] - recall[i]) * precision[i + 1])

    return ap

def res_list(result_list):
    result = []
    for res in result_list:
        image_id = id2name_dict[res["image_id"]]
        kps = res["keypoints"]
        score = res["score"]
        cat = res["category_id"]
        if score < thresh:
            continue

        line = [kps[0], kps[1], kps[3], kps[4]]
        existing_item = next((x for x in result if x["image_id"] == image_id), None)
        if existing_item is None:
            new_item = {"image_id": image_id, "lines": [line], "score": [score]}
            result.append(new_item)
        else:
            existing_item["lines"].append(line)
            existing_item["score"].append(score)

    return result
        


def test():
    with open(test_file,'r') as _res:
        result_list = json.load(_res)
        print('evaluating the results on the {} dataset'.format(dataset_name))

        with open(ann_file,'r') as _ann:
            annotations_list = json.load(_ann)
        annotations_dict = {
            ann['filename']: ann for ann in annotations_list
        }
        results_list = res_list(result_list)
        
        
        for th in threshold:
            tp_list, fp_list, scores_list = [],[],[]
            n_gt = 0
            for res in tqdm(results_list):
                filename = res['image_id']
                gt = annotations_dict[filename]
                lines_pred = np.array(res['lines'],dtype=np.float32)
                scores = np.array(res['score'],dtype=np.float32)
                sort_idx = np.argsort(-scores)
                
                lines_pred = lines_pred[sort_idx]
                scores = scores[sort_idx]
                # import pdb; pdb.set_trace()
                lines_pred[:,0] *= 128/float(gt['width'])
                lines_pred[:,1] *= 128/float(gt['height'])
                lines_pred[:,2] *= 128/float(gt['width'])
                lines_pred[:,3] *= 128/float(gt['height'])
                # 这里res也可以存一个width 和 height

                lines_gt   = np.array(gt['lines'],dtype=np.float32)
                lines_gt[:,0]  *= 128/float(gt['width'])
                lines_gt[:,1]  *= 128/float(gt['height'])
                lines_gt[:,2]  *= 128/float(gt['width'])
                lines_gt[:,3]  *= 128/float(gt['height'])

                tp, fp = TPFP(lines_pred,lines_gt,th)
                
                n_gt += lines_gt.shape[0]
                tp_list.append(tp)
                fp_list.append(fp)
                scores_list.append(scores)

            tp_list = np.concatenate(tp_list)
            fp_list = np.concatenate(fp_list)
            scores_list = np.concatenate(scores_list)
            idx = np.argsort(scores_list)[::-1]
            tp = np.cumsum(tp_list[idx])/n_gt
            fp = np.cumsum(fp_list[idx])/n_gt
            rcs = tp
            pcs = tp/np.maximum(tp+fp,1e-9)
            sAP = AP(tp,fp)*100
            sAP_string = 'sAP {} = {:.1f}'.format(th,sAP)
            print(sAP_string)


if __name__ == "__main__":
    test()