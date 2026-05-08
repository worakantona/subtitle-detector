#!/usr/bin/env python3
"""
Subtitle & Logo Detector - GUI Launcher
Opens the graphical interface for subtitle and logo detection.

Usage:
    python3 gui.py

Requirements:
    pip install opencv-python numpy pillow
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

# Import and launch GUI
try:
    import tkinter as tk
    from PIL import Image
    from gui import main
    main()
except ImportError as e:
    print("❌ Missing required package:", str(e))
    print("\n📦 Install with:")
    print("   pip install opencv-python numpy pillow")
    print("\nOr try CLI mode:")
    print("   python3 run.py <video_file>")
    sys.exit(1)