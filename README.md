


```

cd /weka/home-feiyin/code/baselines/movie_data_processing
python src/extract_clips_6.py \
    --video "/weka/home-feiyin/code/baselines/movie_data_processing/dataset/movie_2/firewall.mp4" \
    --output /weka/home-feiyin/code/baselines/movie_data_processing/dataset/output/firewall_v6 \
    --duration 6.0 --min_sep 1.0 --threshold 0.15

python src/html_gallery_generator.py \
    --input /weka/home-feiyin/code/baselines/movie_data_processing/dataset/output/firewall_v6 \
    --output /weka/home-feiyin/code/baselines/movie_data_processing/dataset/output/firewall_v6/index.html

python src/merge_video_folders.py \
    /weka/home-feiyin/code/baselines/movie_data_processing/dataset/output/firewall_v6 \
    /weka/home-feiyin/code/baselines/movie_data_processing/dataset/output/random_hearts_v6 \
    /weka/home-feiyin/code/baselines/movie_data_processing/dataset/output/Merge_firewall_random_hearts_v6 \
    --threshold 0.25 \
    --cache_dir /weka/home-feiyin/code/baselines/movie_data_processing/dataset/output/Merge_firewall_random_hearts/cache
```