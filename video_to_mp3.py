import os
import subprocess
import re

input_folder = "videos"
output_folder = "audios"

os.makedirs(output_folder, exist_ok=True)

files = os.listdir(input_folder)

for file in files:
    if not file.lower().endswith(".mp4"):
        continue
    
    print(f"Processing: {file}")
    
    # Extract lecture number using regex
    match = re.search(r"Lecture\s*(\d+)", file, re.IGNORECASE)
    
    if match:
        lecture_num = match.group(1)
    else:
        lecture_num = "0"  # fallback if not found
    
    # Clean the title (remove "Lecture X" and extra spaces)
    title = re.sub(r"Lecture\s*\d+\s*", "", file, flags=re.IGNORECASE)
    title = title.replace(".mp4", "").strip()
    title = title.replace("  ", " ")
    title = title.replace(" ", "_")
    
    # Final output name
    output_name = f"{lecture_num}_{title}.mp3"
    
    # Run FFmpeg
    subprocess.run([
        "ffmpeg",
        "-i", f"{input_folder}/{file}",
        f"{output_folder}/{output_name}"
    ])

    print(f"Saved: {output_name}")
