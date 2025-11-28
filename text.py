import whisper
import json
import os

model = whisper.load_model("large-v2")

# Folder paths
audio_folder = r"C:\My_project\New folder\audios"
output_folder = r"C:\My_project\New folder\jsons"

# Create output folder if not exists
os.makedirs(output_folder, exist_ok=True)

# List all mp3 files in audios folder
audio_files = [f for f in os.listdir(audio_folder) if f.endswith(".mp3")]

for audio in audio_files:
    path = os.path.join(audio_folder, audio)

    # Extract metadata
    number = audio.split("_")[0]
    title = audio[len(number)+1:-4]

    print("Processing:", number, title)

    # Transcribe + translate to English
    result = model.transcribe(
        audio=path,
        language="hi",
        task="translate",
        word_timestamps=False
    )

    # Create chunk list
    chunks = []
    for segment in result["segments"]:
        chunks.append({
            "number": number,
            "title": title,
            "start": segment["start"],
            "end": segment["end"],
            "text": segment["text"]
        })

    output_data = {
        "chunks": chunks,
        "text": result["text"]
    }

    # Save JSON output
    output_path = os.path.join(output_folder, audio + ".json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print("Saved:", output_path)

print("\n✅ All files processed successfully!")
