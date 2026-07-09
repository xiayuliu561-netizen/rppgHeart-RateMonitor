import numpy as np
import h5py
import cv2
import pandas as pd
import time


def video2rgb(video_path, landmark_path):
    landmark = pd.read_csv(landmark_path)

    total_num_frame = len(landmark)
    bbox_avg = np.zeros((total_num_frame, 3))
    roi_avg = np.zeros((total_num_frame, 3))
    new_roi_avg = np.zeros((total_num_frame, 3))
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)

    ##### find the first success face #######
    for frame_num in range(total_num_frame):

        if landmark[' success'][frame_num]:

            lm_x = []
            lm_y = []
            for lm_num in range(68):
                lm_x.append(landmark[' x_%d'%lm_num][frame_num])
                lm_y.append(landmark[' y_%d'%lm_num][frame_num])

            lm_x = np.array(lm_x)
            lm_y = np.array(lm_y)

            minx = np.min(lm_x)
            maxx = np.max(lm_x)
            miny = np.min(lm_y)
            maxy = np.max(lm_y)

            y_range_ext = (maxy-miny)*0.2
            miny = miny - y_range_ext


            cnt_x = np.round((minx+maxx)/2).astype('int')
            cnt_y = np.round((maxy+miny)/2).astype('int')

            break

    bbox_size=np.round(1.5*(maxy-miny)).astype('int')

    for frame_num in range(total_num_frame):

        if landmark[' success'][frame_num]:

            lm_x = []
            lm_y = []
            for lm_num in range(68):
                lm_x.append(landmark[' x_%d'%lm_num][frame_num])
                lm_y.append(landmark[' y_%d'%lm_num][frame_num])

            lm_x = np.array(lm_x)
            lm_y = np.array(lm_y)

            minx = np.min(lm_x)
            maxx = np.max(lm_x)
            miny = np.min(lm_y)
            maxy = np.max(lm_y)

            y_range_ext = (maxy-miny)*0.2
            miny = miny - y_range_ext


            cnt_x = np.round((minx+maxx)/2).astype('int')
            cnt_y = np.round((maxy+miny)/2).astype('int')

        ret, frame = cap.read()
        if not ret:
            print(f"Warning: Video ended at frame {frame_num}, but landmarks expected more.")
            break  # 直接跳出循环，不要往下走了

            # 只有当 ret 为 True 时，frame 才有内容，才能转换颜色
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        if not ret:
            print("Can't receive frame (stream end?). Exiting ...")
            break

        ########## for bbox ################
        bbox_half_size = int(bbox_size/2)

        face = np.take(frame, range(cnt_y-bbox_half_size, cnt_y+bbox_half_size),0, mode='clip')
        face = np.take(face, range(cnt_x-bbox_half_size, cnt_x+bbox_half_size),1, mode='clip')

        bbox_avg[frame_num] = np.mean(face, (0,1))

        ########### for ROI ###############
        roi_mask = np.zeros_like(frame).astype('uint8')
        roi_points = np.array([lm_x[1:16], lm_y[1:16]], 'int32').T
        cv2.fillPoly(roi_mask, [roi_points], (1,1,1))

        mask_frame = frame * roi_mask
        roi_avg[frame_num] = np.sum(mask_frame,(0,1)) / np.sum(roi_mask[:,:,0])


        ########### for ROI new ###############
        roi_mask = np.zeros_like(frame).astype('uint8')

        chosen_idx = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,45,46,47,42,35,54, 55,56,57,58,59,48, 31,39,40,41,36]
        roi_points = np.array([lm_x[chosen_idx], lm_y[chosen_idx]], 'int32').T
        cv2.fillPoly(roi_mask, [roi_points], (1,1,1))

        chosen_idx = [17,17,18,19,20,21,22,23,24,25,26,26]
        chosen_x = lm_x[chosen_idx]
        chosen_y = lm_y[chosen_idx]
        chosen_y[0] -= y_range_ext*1.2
        chosen_y[-1] -= y_range_ext*1.2
        roi_points = np.array([chosen_x, chosen_y], 'int32').T
        cv2.fillPoly(roi_mask, [roi_points], (1,1,1))

        mask_frame = frame * roi_mask
        new_roi_avg[frame_num] = np.sum(mask_frame,(0,1)) / np.sum(roi_mask[:,:,0])

    cap.release()

    # 🛑 修复点：去掉尾部多余的 0
    # 如果实际上只跑到了 frame_num 这一帧，那后面的都是 0，必须切掉！
    # 注意：这里的 frame_num 变量保留了循环结束时的值
    final_data = new_roi_avg[:frame_num]

    # 双重保险：万一前面有全黑的帧导致全0，这里也可以过滤一下（可选）
    # 但核心是上面这一行切片

    return final_data