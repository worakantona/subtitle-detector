# Subtitle & Logo Detector

A Python tool to detect **burned-in subtitles** and **logos** in video files.

## Features

- 🔍 **Burned-in Subtitle Detection** - Detects text in typical subtitle zones (bottom 25% of frame)
- 🖼️ **Logo Detection** - Template matching for known logos
- 📊 **Frame Analysis** - Analyzes frames at configurable sample rates
- 📄 **JSON Export** - Machine-readable analysis reports
- 💡 **Recommendations** - Actionable feedback for video processing

## Installation

```bash
cd projects/subtitle-logo-detector
pip install -r requirements.txt
```

## Usage

### Basic Analysis

```bash
python3 run.py video.mp4
```

### With Logo Templates

Put logo PNG/JPG files in a folder, then:

```bash
python3 run.py video.mp4 --logo-templates ./my-logos
```

### Thorough Analysis (every frame)

```bash
python3 run.py video.mp4 --sample-rate 1
```

### Export Report

```bash
python3 run.py video.mp4 --output report.json
```

## How It Works

1. **Frame Extraction** - Opens video and samples frames at regular intervals
2. **Subtitle Zone Analysis** - Looks at bottom 25% of frames for text-like regions
3. **Edge Detection** - Uses Canny edge detection to find rectangular text patterns
4. **Logo Matching** - Compares regions against known logo templates (if provided)
5. **Consistency Check** - If patterns appear in >50% of frames = burned-in subtitle

## Options

| Option | Description | Default |
|--------|-------------|---------|
| `--logo-templates` | Folder with logo PNG/JPG files | None |
| `--sample-rate` | Analyze every N frames | 5 |
| `--confidence` | Detection threshold (0-1) | 0.6 |
| `--output` | Export JSON report | None |

## Output

```
📋 DETECTION REPORT
──────────────────────────────────────────────────────────────
🔍 DETECTION RESULTS
   📝 BURNED-IN SUBTITLES: YES ✅
      Detected in 47 frames (94% of analyzed)
   🖼️ LOGOS: Not detected

💡 RECOMMENDATIONS
   ⚠️ BURNED-IN SUBTITLES DETECTED: Subtitles appear in >50% of frames.
      Consider using video with separate subtitle files (.srt/.vtt) for flexibility.
```

## Project Structure

```
subtitle-logo-detector/
├── src/
│   └── detector.py          # Main detection engine
├── models/                   # (Add logo templates here)
├── samples/                  # (Test videos here)
├── tests/
├── requirements.txt
├── run.py                    # Simple launcher
└── README.md
```

## Limitations

- Subtitle detection works best for **typical positioned subtitles** (bottom, center)
- Logo detection requires **known logos** as template images
- Animated/burning subtitles may have lower detection rates
- Recommend manual review for professional production work