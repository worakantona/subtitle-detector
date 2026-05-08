#!/usr/bin/env python3
"""
Subtitle & Logo Detection - Simple Launcher
Detects burned-in subtitles and logos in video files.

Usage:
    python3 run.py <video_file> [--logo-templates ./logos] [--sample-rate 5]

For help:
    python3 run.py --help
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from detector import SubtitleLogoDetector, print_analysis_report, export_json

def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Detect burned-in subtitles and logos in videos"
    )
    parser.add_argument('video_path', help="Path to video file")
    parser.add_argument('--logo-templates', '-lt', 
                        help="Path to folder containing logo template images")
    parser.add_argument('--sample-rate', '-sr', type=int, default=5,
                        help="Analyze every N frames (default: 5)")
    parser.add_argument('--confidence', '-c', type=float, default=0.6,
                        help="Detection confidence threshold 0-1 (default: 0.6)")
    parser.add_argument('--output', '-o',
                        help="Export report to JSON file")
    parser.add_argument('--verbose', '-v', action='store_true',
                        help="Show verbose output")
    
    args = parser.parse_args()
    
    if not Path(args.video_path).exists():
        print(f"❌ Error: Video file not found: {args.video_path}")
        sys.exit(1)
    
    print("🔧 Initializing detector...")
    
    detector = SubtitleLogoDetector(
        logo_templates_path=args.logo_templates,
        confidence_threshold=args.confidence
    )
    
    result = detector.analyze_video(args.video_path, sample_rate=args.sample_rate)
    print_analysis_report(result)
    
    if args.output:
        export_json(result, args.output)
    
    # Return exit code based on findings
    if result.has_subtitles or result.has_logos:
        sys.exit(1)  # Issues found
    else:
        sys.exit(0)  # Clean video


if __name__ == "__main__":
    main()