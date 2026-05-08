#!/usr/bin/env python3
"""
Burned-in Subtitle & Logo Detector
Detects burned-in subtitles and logos in short videos using:
- OpenCV for frame extraction and analysis
- Template matching for logo detection
- Position-based detection for burned-in subtitles
- Color/texture analysis for visual artifacts

Author: Chathai AI Assistant
"""

import cv2
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple, Optional
import json
from datetime import datetime
import argparse


@dataclass
class DetectedRegion:
    """Represents a detected region of interest."""
    region_type: str  # "subtitle" or "logo"
    frame_number: int
    bbox: Tuple[int, int, int, int]  # x, y, w, h
    confidence: float
    description: str


@dataclass
class AnalysisResult:
    """Complete analysis result for a video."""
    video_path: str
    has_subtitles: bool
    has_logos: bool
    subtitle_regions: List[DetectedRegion]
    logo_regions: List[DetectedRegion]
    total_frames: int
    analyzed_frames: int
    duration_seconds: float
    resolution: Tuple[int, int]
    recommendations: List[str]


class SubtitleLogoDetector:
    """Main detector class for burned-in subtitles and logos."""
    
    def __init__(self, 
                 logo_templates_path: Optional[str] = None,
                 subtitle_zone_bottom: float = 0.25,  # Bottom 25% is likely subtitle zone
                 confidence_threshold: float = 0.6):
        """
        Initialize detector.
        
        Args:
            logo_templates_path: Path to folder containing logo template images
            subtitle_zone_bottom: Percentage of frame height considered subtitle zone
            confidence_threshold: Minimum confidence to report detection
        """
        self.logo_templates_path = logo_templates_path
        self.subtitle_zone_bottom = subtitle_zone_bottom
        self.confidence_threshold = confidence_threshold
        self.logo_templates = []
        self._load_logo_templates()
    
    def _load_logo_templates(self):
        """Load logo templates if path provided."""
        if self.logo_templates_path and Path(self.logo_templates_path).exists():
            template_dir = Path(self.logo_templates_path)
            for img_path in template_dir.glob("*"):
                if img_path.suffix.lower() in ['.png', '.jpg', '.jpeg', '.bmp']:
                    template = cv2.imread(str(img_path))
                    if template is not None:
                        self.logo_templates.append({
                            'name': img_path.stem,
                            'image': template
                        })
                        print(f"  ✓ Loaded logo template: {img_path.name}")
    
    def analyze_video(self, video_path: str, sample_rate: int = 5) -> AnalysisResult:
        """
        Analyze a video file for burned-in subtitles and logos.
        
        Args:
            video_path: Path to input video
            sample_rate: Analyze every N frames (lower = more thorough but slower)
            
        Returns:
            AnalysisResult with detection findings
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / fps if fps > 0 else 0
        
        print(f"\n📹 Analyzing: {video_path.name}")
        print(f"   Resolution: {width}x{height} | FPS: {fps:.2f} | Duration: {duration:.1f}s")
        print(f"   Total frames: {total_frames} | Analyzing every {sample_rate} frames")
        
        subtitle_regions = []
        logo_regions = []
        frame_count = 0
        analyzed = 0
        
        # Store frames for comparison
        previous_frame = None
        frame_diffs = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % sample_rate == 0:
                analyzed += 1
                
                # Detect subtitles in bottom zone
                subtitle_hits = self._detect_subtitle_zone(frame, height, width)
                for hit in subtitle_hits:
                    subtitle_regions.append(hit)
                
                # Detect logos using template matching
                logo_hits = self._detect_logos(frame)
                for hit in logo_hits:
                    logo_regions.append(hit)
                
                # Track frame differences for scene change detection
                if previous_frame is not None:
                    diff = self._calculate_frame_diff(previous_frame, frame)
                    frame_diffs.append(diff)
                
                previous_frame = frame.copy()
                
                # Progress indicator
                if analyzed % 10 == 0:
                    print(f"   Analyzing frame {frame_count}/{total_frames}...")
            
            frame_count += 1
        
        cap.release()
        
        # Generate recommendations
        recommendations = self._generate_recommendations(
            subtitle_regions, logo_regions, analyzed, frame_diffs
        )
        
        return AnalysisResult(
            video_path=str(video_path),
            has_subtitles=len(subtitle_regions) > 0,
            has_logos=len(logo_regions) > 0,
            subtitle_regions=subtitle_regions,
            logo_regions=logo_regions,
            total_frames=total_frames,
            analyzed_frames=analyzed,
            duration_seconds=duration,
            resolution=(width, height),
            recommendations=recommendations
        )
    
    def _detect_subtitle_zone(self, frame: np.ndarray, height: int, width: int) -> List[DetectedRegion]:
        """Detect potential burned-in subtitles in the bottom zone of the frame."""
        detections = []
        
        # Focus on bottom portion where subtitles usually appear
        bottom_zone_start = int(height * (1 - self.subtitle_zone_bottom))
        bottom_zone = frame[bottom_zone_start:, :]
        
        # Convert to grayscale
        gray = cv2.cvtColor(bottom_zone, cv2.COLOR_BGR2GRAY)
        
        # Detect edges (text often has high contrast edges)
        edges = cv2.Canny(gray, 50, 150)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            
            # Filter by size - text regions are usually rectangular and reasonably sized
            aspect_ratio = w / h if h > 0 else 0
            if (20 < w < width * 0.8 and 5 < h < 60 and 
                0.5 < aspect_ratio < 15 and h > 8):
                
                # Check if region has text-like properties (high variance in intensity)
                roi = gray[y:y+h, x:x+w]
                intensity_variance = np.var(roi)
                
                if intensity_variance > 100:  # Text has high variance
                    confidence = min(intensity_variance / 500, 0.95)
                    
                    if confidence >= self.confidence_threshold:
                        detections.append(DetectedRegion(
                            region_type="subtitle",
                            frame_number=-1,  # Will be set by caller
                            bbox=(x, bottom_zone_start + y, w, h),
                            confidence=confidence,
                            description=f"Potential subtitle text at bottom zone, size {w}x{h}"
                        ))
        
        return detections
    
    def _detect_logos(self, frame: np.ndarray) -> List[DetectedRegion]:
        """Detect logos using template matching."""
        detections = []
        
        for template_info in self.logo_templates:
            template = template_info['image']
            
            # Template matching
            result = cv2.matchTemplate(frame, template, cv2.TM_CCOEFF_NORMED)
            
            # Find matches above threshold
            threshold = 0.7
            locations = np.where(result >= threshold)
            
            for pt in zip(*locations[::-1]):
                confidence = float(result[pt[1], pt[0]])
                
                if confidence >= self.confidence_threshold:
                    h, w = template.shape[:2]
                    detections.append(DetectedRegion(
                        region_type="logo",
                        frame_number=-1,
                        bbox=(pt[0], pt[1], w, h),
                        confidence=confidence,
                        description=f"Logo matched: {template_info['name']}"
                    ))
        
        return detections
    
    def _calculate_frame_diff(self, frame1: np.ndarray, frame2: np.ndarray) -> float:
        """Calculate difference between two frames (0-1 scale)."""
        diff = cv2.absdiff(frame1, frame2)
        return np.mean(diff) / 255.0
    
    def _generate_recommendations(self, 
                                  subtitle_regions: List[DetectedRegion],
                                  logo_regions: List[DetectedRegion],
                                  analyzed_frames: int,
                                  frame_diffs: List[float]) -> List[str]:
        """Generate actionable recommendations based on findings."""
        recommendations = []
        
        if len(subtitle_regions) > 0:
            # Check if subtitles appear consistently (burned-in indicator)
            subtitle_count = len(subtitle_regions)
            coverage = subtitle_count / analyzed_frames if analyzed_frames > 0 else 0
            
            if coverage > 0.5:
                recommendations.append(
                    "⚠️ BURNED-IN SUBTITLES DETECTED: Subtitles appear in >50% of frames. "
                    "Consider using video with separate subtitle files (.srt/.vtt) for flexibility."
                )
            elif coverage > 0.2:
                recommendations.append(
                    "ℹ️ PARTIAL SUBTITLE PRESENCE: Some frames show text-like content. "
                    "Manual review recommended to confirm subtitle presence."
                )
        
        if len(logo_regions) > 0:
            unique_logos = len(set(r.description for r in logo_regions))
            recommendations.append(
                f"🖼️ LOGO DETECTED: Found {len(logo_regions)} instances of {unique_logos} unique logo(s). "
                "Use clean video source or request broadcaster logo-free version."
            )
        
        if len(subtitle_regions) == 0 and len(logo_regions) == 0:
            recommendations.append(
                "✅ CLEAN VIDEO: No obvious burned-in subtitles or logos detected. "
                "Video appears clean for reuse."
            )
        
        return recommendations


def print_analysis_report(result: AnalysisResult):
    """Print a formatted analysis report."""
    print("\n" + "="*60)
    print("📋 DETECTION REPORT")
    print("="*60)
    
    print(f"\n🎬 Video: {Path(result.video_path).name}")
    print(f"   Duration: {result.duration_seconds:.1f}s | Resolution: {result.resolution[0]}x{result.resolution[1]}")
    print(f"   Frames analyzed: {result.analyzed_frames} of {result.total_frames}")
    
    print(f"\n{'─'*60}")
    print("🔍 DETECTION RESULTS")
    print(f"{'─'*60}")
    
    # Subtitles
    sub_count = len(result.subtitle_regions)
    if result.has_subtitles:
        print(f"\n   📝 BURNED-IN SUBTITLES: YES ✅")
        print(f"      Detected in {sub_count} frames")
        if sub_count > 0:
            sample = result.subtitle_regions[0]
            print(f"      Sample bbox: {sample.bbox}, confidence: {sample.confidence:.2f}")
    else:
        print(f"\n   📝 BURNED-IN SUBTITLES: Not detected")
    
    # Logos
    logo_count = len(result.logo_regions)
    if result.has_logos:
        print(f"\n   🖼️ LOGOS: YES")
        unique = len(set(r.description for r in result.logo_regions))
        print(f"      Detected {logo_count} instances ({unique} unique logo type(s))")
    else:
        print(f"\n   🖼️ LOGOS: Not detected")
    
    # Recommendations
    print(f"\n{'─'*60}")
    print("💡 RECOMMENDATIONS")
    print(f"{'─'*60}")
    for rec in result.recommendations:
        print(f"\n   {rec}")
    
    print("\n" + "="*60)


def export_json(result: AnalysisResult, output_path: str):
    """Export analysis result to JSON."""
    data = {
        'video_path': result.video_path,
        'video_name': Path(result.video_path).name,
        'duration_seconds': result.duration_seconds,
        'resolution': {'width': result.resolution[0], 'height': result.resolution[1]},
        'total_frames': result.total_frames,
        'analyzed_frames': result.analyzed_frames,
        'detections': {
            'has_burned_in_subtitles': result.has_subtitles,
            'subtitle_detection_count': len(result.subtitle_regions),
            'has_logos': result.has_logos,
            'logo_detection_count': len(result.logo_regions),
        },
        'recommendations': result.recommendations,
        'analysis_timestamp': datetime.now().isoformat()
    }
    
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"\n📄 Report exported to: {output_path}")


def export_srt_offsets(result: AnalysisResult, output_path: str, 
                       subtitle_y_start: int = None, subtitle_height: int = None):
    """
    Export subtitle region coordinates as time-coded offsets.
    Useful for post-production to know where burned-in subtitles are.
    """
    if not result.subtitle_regions:
        print("No subtitle regions to export.")
        return
    
    fps = result.total_frames / result.duration_seconds if result.duration_seconds > 0 else 30
    subtitle_y_start = subtitle_y_start or result.resolution[1] - 100
    
    lines = [
        "NOTE: Burned-in subtitle regions detected",
        f"Video: {Path(result.video_path).name}",
        f"Subtitle zone: y={subtitle_y_start} to y={subtitle_y_start + subtitle_height or 60}",
        f"Detected in {len(result.subtitle_regions)} frames",
        ""
    ]
    
    for i, region in enumerate(result.subtitle_regions[:20]):  # Limit to first 20
        frame_time = region.frame_number / fps if fps > 0 else 0
        minutes = int(frame_time // 60)
        seconds = frame_time % 60
        timecode = f"{minutes:02d}:{seconds:05.2f}"
        lines.append(f"[{timecode}] Frame {region.frame_number}: {region.bbox}, conf={region.confidence:.2f}")
    
    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))
    
    print(f"📄 Subtitle coordinates exported to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Detect burned-in subtitles and logos in videos",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic analysis
  python detector.py video.mp4
  
  # With logo templates
  python detector.py video.mp4 --logo-templates ./logos
  
  # Thorough analysis (every frame)
  python detector.py video.mp4 --sample-rate 1
  
  # Export report to JSON
  python detector.py video.mp4 --output report.json
        """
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
    parser.add_argument('--export-coords',
                        help="Export subtitle coordinates to text file")
    parser.add_argument('--verbose', '-v', action='store_true',
                        help="Show verbose output")
    
    args = parser.parse_args()
    
    # Override confidence if verbose
    if args.verbose:
        print("🔧 Initializing detector...")
    
    detector = SubtitleLogoDetector(
        logo_templates_path=args.logo_templates,
        confidence_threshold=args.confidence
    )
    
    # Run analysis
    result = detector.analyze_video(args.video_path, sample_rate=args.sample_rate)
    
    # Print report
    print_analysis_report(result)
    
    # Export if requested
    if args.output:
        export_json(result, args.output)
    
    if args.export_coords:
        export_srt_offsets(result, args.export_coords)


if __name__ == "__main__":
    main()