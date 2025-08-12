import os
import cv2
import argparse
import numpy as np
import pickle
from datetime import timedelta
import insightface
from insightface.app import FaceAnalysis
import shutil
import tqdm
import torch
import warnings
warnings.simplefilter("ignore", FutureWarning)
from scenedetect import VideoManager, SceneManager
from scenedetect.detectors import ContentDetector


app = FaceAnalysis(providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))


yolo_model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
yolo_model.conf = 0.5 

MAX_WIDTH = 640
MAX_DURATION = 7200  # seconds (2 hours)


def detect_single_person(frame):
    """
    """
    results = yolo_model(frame)
    persons = [x for x in results.xyxy[0].cpu().numpy() if int(x[5]) == 0]
    return len(persons) == 1


def extract_embeddings(frames, cache_path=None, use_cache=False):
    """
    """
    if use_cache and cache_path and os.path.exists(cache_path):
        with open(cache_path, 'rb') as f:
            return pickle.load(f)

    embeddings = []
    for idx, frame in frames:
        if not detect_single_person(frame):
            continue
        faces = app.get(frame)
        if len(faces) != 1:
            continue
        embeddings.append((idx, faces[0].embedding, frame))

    if use_cache and cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, 'wb') as f:
            pickle.dump(embeddings, f)
    return embeddings


def cosine_similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def seconds_to_timecode(sec):
    t = timedelta(seconds=sec)
    total = str(t)
    if "." in total:
        total = total[:total.find('.')]
    return total


def resize_frame_if_needed(frame, max_width=MAX_WIDTH):
    h, w = frame.shape[:2]
    if w > max_width:
        scale = max_width / w
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
    return frame

def detect_shots(video_path, fps, min_scene_sec=4.0, threshold=30.0):
    """
    """
    min_scene_len = int(fps * min_scene_sec)
    video_manager = VideoManager([video_path])
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=threshold,
                                               min_scene_len=min_scene_len))
    video_manager.start()
    scene_manager.detect_scenes(frame_source=video_manager)
    scene_list = scene_manager.get_scene_list()
    shots = [(start.get_frames(), end.get_frames()) for start, end in scene_list]
    video_manager.release()
    return shots

def process_single_video(video_path, clip_duration, min_sep, threshold, cache_dir, shot_min_sec=4.0, consistency_k=4):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    basename = os.path.splitext(os.path.basename(video_path))[0]
    cache_path = os.path.join(cache_dir, f"{basename}_embeds.pkl")

    shots = detect_shots(video_path, fps, min_scene_sec=shot_min_sec)
    if not shots:
        return []

    infos = []
    last_clip_time = -min_sep

    for shot_idx, (start_f, end_f) in enumerate(shots):
        start_sec = start_f / fps
        if start_sec - last_clip_time < min_sep:
            continue

        sampled = []
        for sec in range(int(start_sec), int(end_f/fps)+1):
            fno = int(sec * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, fno)
            ret, frame = cap.read()
            if not ret:
                break
            frame = resize_frame_if_needed(frame)
            if detect_single_person(frame):
                sampled.append((fno, frame))

        # 2)
        shot_cache = cache_path.replace('.pkl', f'_shot{shot_idx}.pkl')
        emb_list = extract_embeddings(sampled, shot_cache, use_cache=True)
        # emb_list: [(frame_no, embedding, frame), ...]

        # 3) 
        if len(emb_list) < consistency_k:
            continue

        # 
        for i in range(len(emb_list) - consistency_k + 1):
            window = emb_list[i:i+consistency_k]
            # a) 
            times = [fno/fps for fno, _, _ in window]
            if any(times[j+1] - times[j] > 1.1 for j in range(consistency_k-1)):
                continue
            # b) embedding consistency
            ref = window[0][1]
            if all(cosine_similarity(ref, emb) >= threshold for _, emb, _ in window):
                # 
                clip_start = window[0][0]
                clip_end   = window[-1][0]
                first_frame = window[0][2]
                infos.append({
                    'video': video_path,
                    'start_sec': clip_start / fps,
                    'first_emb': ref,
                    'first_frame': first_frame,
                    'clip_range': (clip_start, clip_end)
                })
                last_clip_time = clip_start / fps
                break  # 
        # end for window
    # end for shot
    cap.release()
    return infos

def save_clip(video_path, clip_range, out_path):
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, clip_range[0])
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
    for f in range(clip_range[0], clip_range[1]):
        ret, frm = cap.read()
        if not ret:
            break
        writer.write(frm)
    writer.release()
    cap.release()


def main(args):
    # 
    all_clips = []
    for vid in args.videos:
        all_clips.extend(process_single_video(
            vid, args.duration, args.min_sep, args.threshold, args.cache_dir))

    print(f"Total clips extracted: {len(all_clips)}")
    # 
    person_dirs = []  # list of {'emb': embedding, 'dir': path}
    os.makedirs(args.output, exist_ok=True)

    for idx, info in enumerate(all_clips):
        emb = info['first_emb']
        assigned = False
        for person in person_dirs:
            similarity = cosine_similarity(emb, person['emb'])
            # print(f"Clip {idx:04d} similarity with {person['dir']}: {similarity:.4f}")
            if similarity >= args.threshold:
                folder = person['dir']
                assigned = True
                break
        if not assigned:
            person_id = len(person_dirs) + 1
            folder = os.path.join(args.output, f"{person_id:04d}")
            os.makedirs(folder, exist_ok=True)
            person_dirs.append({'emb': emb, 'dir': folder})
        # save clip and keyframe
        clip_name = f"clip_{idx:04d}.mp4"
        out_clip = os.path.join(folder, clip_name)
        save_clip(info['video'], info['clip_range'], out_clip)
        # keyframe
        keyframe_path = os.path.join(folder, f"keyframe_{idx:04d}.jpg")
        # import pdb; pdb.set_trace()
        cv2.imwrite(keyframe_path, info['first_frame'])
        print(f"Saved to {folder}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--videos', type=str, nargs='+', required=True, help='')
    parser.add_argument('--output', type=str, required=True, help='')
    parser.add_argument('--duration', type=float, default=5.0, help='')
    parser.add_argument('--min_sep', type=float, default=10.0, help='')
    parser.add_argument('--threshold', type=float, default=0.6, help='')
    parser.add_argument('--use_cache', action='store_true', help='')
    parser.add_argument('--cache_dir', type=str, default='./cache', help='')
    args = parser.parse_args()
    main(args)


"""

source ~/.bashrc
source /etc/profile.d/modules.sh
module load cuda/12.1
conda deactivate
source /weka/home-feiyin/venv/h100/bin/activate

cd /weka/home-feiyin/code/baselines/movie_data_processing
python src/extract_clips_6.py \
    --video "/weka/home-feiyin/code/baselines/movie_data_processing/dataset/movie_2/firewall.mp4" \
    --output /weka/home-feiyin/code/baselines/movie_data_processing/dataset/output/firewall_v6 \
    --duration 6.0 --min_sep 1.0 --threshold 0.15

python src/extract_clips_6.py \
    --video "/weka/home-feiyin/code/baselines/movie_data_processing/dataset/movie_2/random_hearts.mp4" \
    --output /weka/home-feiyin/code/baselines/movie_data_processing/dataset/output/random_hearts_v6 \
    --duration 6.0 --min_sep 1.0 --threshold 0.15


python src/extract_clips_5.py \
    --video "/weka/home-feiyin/code/baselines/movie_data_processing/dataset/VidCombo/Action Thriller Movies 2023 - Firewall 2006 Full Movie HD -Best Harrison Ford Action Movies English.mp4" \
    --output /weka/home-feiyin/code/baselines/movie_data_processing/dataset/output/Action_0.15 \
    --duration 6.0 --min_sep 1.0 --threshold 0.15

    --use_cache \
    --cache_dir /weka/home-feiyin/code/baselines/movie_data_processing/dataset/output/theollow_\(1080p\)/cache

"""