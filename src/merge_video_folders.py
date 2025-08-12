import os
import shutil
import cv2
import numpy as np
import pickle
import tqdm
from pathlib import Path

from insightface.app import FaceAnalysis
import shutil
import tqdm
import torch
import warnings
warnings.simplefilter("ignore", FutureWarning)


# 
app = FaceAnalysis(providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640)) #det_size=(736, 1280))


yolo_model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
yolo_model.conf = 0.5  # 

MAX_WIDTH = 640
MAX_DURATION = 7200  # seconds (2 hours)

# 
# detect_single_person(frame: np.ndarray) -> bool
# app.get(frame: np.ndarray) -> List[Face], Face.embedding: np.ndarray

def detect_single_person(frame):
    """
    """
    results = yolo_model(frame)
    persons = [x for x in results.xyxy[0].cpu().numpy() if int(x[5]) == 0]
    return len(persons) == 1


def extract_embeddings(frames, cache_path=None, use_cache=False):
    """
    Returns:
        List of tuples (frame_idx, embedding, frame_array)
    """
    if use_cache and cache_path and os.path.exists(cache_path):
        with open(cache_path, 'rb') as f:
            return pickle.load(f)

    embeddings = []
    for idx, frame in tqdm.tqdm(frames):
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


def extract_embedding(image_path: str, cache_dir: str = None, use_cache=False) -> np.ndarray:
    """
    """
    img = cv2.imread(image_path)
    frames = [(0, img)]
    cache_path = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, os.path.basename(image_path) + '.pkl')
    embs = extract_embeddings(frames, cache_path, use_cache)
    if embs:
        return embs[0][1]
    else:
        return []
        raise ValueError(f"No face embedding found in {image_path}")


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def merge_video_folders(
    folder1: str,
    folder2: str,
    output: str,
    threshold: float,
    cache_dir: str = None
) -> None:
    """
    """
    os.makedirs(output, exist_ok=True)

    all_items = []  # list of dict: {'clip': path, 'keyframe': path}
    for base in [folder1, folder2]:
        for person_dir in Path(base).iterdir():
            if not person_dir.is_dir():
                continue
            for file in person_dir.iterdir():
                if file.suffix.lower() == '.mp4':
                    clip_path = str(file)
                    frame_name = file.stem.replace('clip', 'keyframe') + '.jpg'
                    keyframe_path = str(person_dir / frame_name)
                    if os.path.exists(keyframe_path):
                        all_items.append({'clip': clip_path, 'keyframe': keyframe_path})

    person_groups = []  # list of {'embs': [...], 'dir': path}

    for idx, item in enumerate(all_items):
        image_path = item['keyframe']
        clip_path = item['clip']
        emb = extract_embedding(image_path, cache_dir, False)

        if emb is None or len(emb) == 0:
            print(f"[WARN] No embedding found for {image_path}, skipping.")
            continue

        assigned = False
        for person in person_groups:
            sims = [cosine_similarity(emb, existing_emb) for existing_emb in person['embs']]
            if sims and max(sims) >= threshold:
                target_dir = person['dir']
                person['embs'].append(emb)
                assigned = True
                break

        if not assigned:
            person_id = len(person_groups) + 1
            target_dir = os.path.join(output, f"{person_id:04d}")
            os.makedirs(target_dir, exist_ok=True)
            person_groups.append({'embs': [emb], 'dir': target_dir})

        # Copy or move image to target_dir
        filename = os.path.basename(image_path)
        dst_path = os.path.join(target_dir, filename)
        os.makedirs(target_dir, exist_ok=True)
        shutil.copy(image_path, dst_path)
        # Copy or move clip to target_dir
        clip_filename = os.path.basename(clip_path)
        clip_dst_path = os.path.join(target_dir, clip_filename)
        shutil.copy(clip_path, clip_dst_path)

    print(f"Merged total clips: {len(all_items)} into {len(person_groups)} person folders.")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Merge two processed video folders by face similarity')
    parser.add_argument('folder1', help='First video data folder')
    parser.add_argument('folder2', help='Second video data folder')
    parser.add_argument('output', help='Output merged folder')
    parser.add_argument('--threshold', type=float, default=0.7, help='Cosine similarity threshold')
    parser.add_argument('--cache_dir', help='Optional cache directory for embeddings')
    args = parser.parse_args()

    merge_video_folders(args.folder1, args.folder2, args.output, args.threshold, args.cache_dir)


"""
python src/merge_video_folders.py \
    /weka/home-feiyin/code/baselines/movie_data_processing/dataset/output/firewall_v6 \
    /weka/home-feiyin/code/baselines/movie_data_processing/dataset/output/random_hearts_v6 \
    /weka/home-feiyin/code/baselines/movie_data_processing/dataset/output/Merge_firewall_random_hearts_v6 \
    --threshold 0.25 \
    --cache_dir /weka/home-feiyin/code/baselines/movie_data_processing/dataset/output/Merge_firewall_random_hearts/cache

"""