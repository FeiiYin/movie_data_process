import os
import argparse
import subprocess
from pathlib import Path

HTML_TEMPLATE = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Face Clips Gallery</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; }}
        .person {{ margin-bottom: 40px; }}
        .person h2 {{ background: #f0f0f0; padding: 10px; border-radius: 4px; }}
        .gallery {{ display: flex; flex-wrap: wrap; gap: 16px; }}
        .item {{ width: 200px; }}
        .item img, .item video {{ width: 100%; border: 1px solid #ccc; border-radius: 4px; }}
        .item video {{ margin-top: 4px; }}
    </style>
</head>
<body>
    <h1>Face Clips Gallery</h1>
    {content}
</body>
</html>
'''

PERSON_SECTION = '''<div class="person">
    <h2>Person {pid}</h2>
    <div class="gallery">
        {items}
    </div>
</div>
'''

ITEM_VIDEO = '''<div class="item">
    <img src="{keyframe}" alt="Keyframe {idx}">
    <video controls preload="metadata">
        <source src="{video}" type="video/mp4">
        Your browser does not support the video tag.
    </video>
</div>'''

def transcode_video(video_path: Path):
    """
    
    """
    fixed_path = video_path.with_name(video_path.stem + '_fixed.mp4')
    cmd = [
        'ffmpeg', '-y', '-i', str(video_path),
        '-c:v', 'libx264', '-preset', 'slow', '-crf', '23',
        '-c:a', 'aac', '-b:a', '128k',
        '-movflags', '+faststart',
        str(fixed_path)
    ]
    subprocess.run(cmd, check=True)
    video_path.unlink()
    fixed_path.rename(video_path)


def generate_gallery(root_dir: Path) -> str:
    content = []
    persons = sorted([d for d in root_dir.iterdir() if d.is_dir()])
    for person_dir in persons:
        pid = person_dir.name
        items_html = []
        for keyframe in sorted(person_dir.glob('keyframe_*.jpg')):
            idx = keyframe.stem.split('_')[1]
            video_file = f'clip_{idx}.mp4'
            video_path = person_dir / video_file
            if not video_path.exists():
                continue
            # person_dir.name/filename
            kf_rel = os.path.join(pid, keyframe.name)
            vid_rel = os.path.join(pid, video_file)
            items_html.append(ITEM_VIDEO.format(
                keyframe=kf_rel,
                video=vid_rel,
                idx=idx
            ))
        if items_html:
            section = PERSON_SECTION.format(pid=pid, items='\n'.join(items_html))
            content.append(section)
    return HTML_TEMPLATE.format(content='\n'.join(content))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--input', '-i', required=True, help='')
    parser.add_argument('--output', '-o', default=None, help='')
    args = parser.parse_args()

    input_path = Path(args.input)
    #
    if True:
        for person_dir in sorted([d for d in input_path.iterdir() if d.is_dir()]):
            for video_file in sorted(person_dir.glob('clip_*.mp4')):
                try:
                    transcode_video(video_file)
                    print(f'Transcoded: {video_file}')
                except subprocess.CalledProcessError as e:
                    print(f'Failed to transcode {video_file}: {e}')

    # 
    output_file = Path(args.output) if args.output else input_path / 'gallery.html'
    html_content = generate_gallery(input_path)
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(html_content)
    print(f'Gallery generated at {output_file}')




"""
python src/html_gallery_generator.py \
    --input /weka/home-feiyin/code/baselines/movie_data_processing/dataset/output/firewall_v6 \
    --output /weka/home-feiyin/code/baselines/movie_data_processing/dataset/output/firewall_v6/index.html

python src/html_gallery_generator.py \
    --input /weka/home-feiyin/code/baselines/movie_data_processing/dataset/output/Merge_firewall_random_hearts_v6 \
    --output /weka/home-feiyin/code/baselines/movie_data_processing/dataset/output/Merge_firewall_random_hearts_v6/index.html
"""