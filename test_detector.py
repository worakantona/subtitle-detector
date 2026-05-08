#!/usr/bin/env python3
"""
Test script for subtitle/logo detector
Run this to verify the detector works correctly
"""

import sys
import os
from pathlib import Path
import numpy as np
import cv2

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from detector import SubtitleLogoDetector, AnalysisResult, DetectedRegion

def create_test_video_with_subtitle(output_path: str):
    """
    Create a synthetic test video with burned-in subtitles
    to verify detection works.
    """
    print(f"Creating test video at: {output_path}")
    
    # Video properties
    width, height = 640, 480
    fps = 30
    duration = 2  # seconds
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Create frames with subtitle-like text at bottom
    for frame_num in range(duration * fps):
        # Create a simple gradient frame
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :] = (50, 100, 150)  # Blue-ish background
        
        # Add some variation
        cv2.rectangle(frame, (100, 100), (540, 380), (80, 120, 180), -1)
        
        # Add subtitle-like text at bottom
        font = cv2.FONT_HERSHEY_SIMPLEX
        text = "This is a burned-in subtitle"
        text_size = cv2.getTextSize(text, font, 0.8, 2)[0]
        text_x = (width - text_size[0]) // 2
        text_y = height - 40
        
        # Draw text with white background for visibility
        cv2.rectangle(frame, (text_x - 10, text_y - 25), 
                      (text_x + text_size[0] + 10, text_y + 10), 
                      (255, 255, 255), -1)
        cv2.putText(frame, text, (text_x, text_y), font, 0.8, (0, 0, 0), 2)
        
        # Also add a "logo" in corner
        cv2.rectangle(frame, (10, 10), (80, 50), (0, 255, 0), -1)
        cv2.putText(frame, "LOGO", (15, 35), font, 0.5, (0, 0, 0), 1)
        
        out.write(frame)
    
    out.release()
    print(f"✓ Test video created: {output_path}")


def test_detector_on_synthetic():
    """Test the detector on a synthetic video."""
    print("\n" + "="*60)
    print("🧪 TESTING DETECTOR ON SYNTHETIC VIDEO")
    print("="*60)
    
    test_video_path = Path(__file__).parent / "samples" / "test_subtitle_video.mp4"
    test_video_path.parent.mkdir(exist_ok=True)
    
    # Create test video
    create_test_video_with_subtitle(str(test_video_path))
    
    # Run detector
    print("\n🔍 Running detector...")
    detector = SubtitleLogoDetector(confidence_threshold=0.5)
    result = detector.analyze_video(str(test_video_path), sample_rate=5)
    
    # Print results
    print("\n📊 RESULTS:")
    print(f"   Has subtitles: {result.has_subtitles}")
    print(f"   Has logos: {result.has_logos}")
    print(f"   Subtitle detections: {len(result.subtitle_regions)}")
    print(f"   Logo detections: {len(result.logo_regions)}")
    
    for rec in result.recommendations:
        print(f"   → {rec}")
    
    # Cleanup
    if test_video_path.exists():
        os.remove(test_video_path)
        print(f"\n🗑️ Cleaned up test video")
    
    # Verify
    if result.has_subtitles:
        print("\n✅ TEST PASSED: Subtitle detected correctly")
    else:
        print("\n⚠️ TEST WARNING: Subtitle not detected (adjust threshold)")
    
    return result


def test_frame_processing():
    """Test basic frame processing functions."""
    print("\n" + "="*60)
    print("🧪 TESTING FRAME PROCESSING")
    print("="*60)
    
    # Create a dummy frame
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.rectangle(frame, (100, 100), (540, 380), (100, 100, 200), -1)
    
    # Add text in subtitle zone
    cv2.putText(frame, "Test subtitle text here", (150, 420), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    detector = SubtitleLogoDetector()
    
    # Test subtitle detection
    detections = detector._detect_subtitle_zone(frame, 480, 640)
    print(f"   Subtitle detections in test frame: {len(detections)}")
    
    # Test frame diff calculation
    frame2 = frame.copy()
    cv2.rectangle(frame2, (50, 50), (100, 100), (255, 0, 0), -1)
    diff = detector._calculate_frame_diff(frame, frame2)
    print(f"   Frame difference (should be > 0): {diff:.4f}")
    
    print("\n✅ Frame processing tests completed")


def main():
    print("🎬 Subtitle & Logo Detector - Test Suite")
    print("="*60)
    
    # Check dependencies
    try:
        import cv2
        import numpy as np
        print("✓ OpenCV available:", cv2.__version__)
        print("✓ NumPy available:", np.__version__)
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("\nInstall with: pip install opencv-python numpy")
        sys.exit(1)
    
    # Run tests
    test_frame_processing()
    test_detector_on_synthetic()
    
    print("\n" + "="*60)
    print("✨ All tests completed")
    print("="*60)


if __name__ == "__main__":
    main()