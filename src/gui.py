#!/usr/bin/env python3
"""
Subtitle & Logo Detector - GUI Application
A simple graphical interface for detecting burned-in subtitles and logos in videos.

Requirements:
    pip install opencv-python numpy pillow

Usage:
    python3 gui.py
"""

import sys
import os
from pathlib import Path
import threading
import json
import cv2
import numpy as np

# Import detector module
sys.path.insert(0, str(Path(__file__).parent))
from detector import SubtitleLogoDetector, AnalysisResult

# Try to import GUI library
try:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox, scrolledtext
    from PIL import Image, ImageTk
    GUI_AVAILABLE = True
except ImportError:
    GUI_AVAILABLE = False
    print("⚠️ tkinter not available. Please install:")
    print("   pip install pillow")
    print("\nRunning in CLI mode instead...")
    print("   python3 run.py <video_file>")


class DetectionGUI:
    """Main GUI application for subtitle/logo detection."""
    
    def __init__(self, root):
        self.root = root
        self.root.title("🎬 Subtitle & Logo Detector")
        self.root.geometry("900x700")
        self.root.minsize(800, 600)
        
        # Style
        self.bg_color = "#1e1e2e"
        self.fg_color = "#cdd6f4"
        self.accent_color = "#89b4fa"
        self.error_color = "#f38ba8"
        self.success_color = "#a6e3a1"
        self.warning_color = "#f9e2af"
        
        self.root.configure(bg=self.bg_color)
        
        # Variables
        self.video_path = tk.StringVar()
        self.logo_templates_path = tk.StringVar()
        self.sample_rate = tk.IntVar(value=5)
        self.confidence_threshold = tk.DoubleVar(value=0.6)
        self.is_analyzing = False
        self.result = None
        
        # Configure styles
        self._configure_styles()
        
        # Build UI
        self._build_header()
        self._build_file_selection()
        self._build_options()
        self._build_control_buttons()
        self._build_results_area()
        self._build_status_bar()
        
        # Center window
        self.root.update_idletasks()
        x = (self.root.winfo_screenwidth() // 2) - (900 // 2)
        y = (self.root.winfo_screenheight() // 2) - (700 // 2)
        self.root.geometry(f"900x700+{x}+{y}")
    
    def _configure_styles(self):
        """Configure ttk styles for dark theme."""
        style = ttk.Style()
        style.theme_use('clam')
        
        style.configure(".", background=self.bg_color, foreground=self.fg_color)
        style.configure("Header.TLabel", font=("Helvetica", 18, "bold"), background=self.bg_color)
        style.configure("Sub.TLabel", font=("Helvetica", 10), background=self.bg_color)
        style.configure("TLabelframe", background=self.bg_color, foreground=self.fg_color)
        style.configure("TLabelframe.Label", background=self.bg_color, foreground=self.accent_color)
        
        style.configure("Accent.TButton", font=("Helvetica", 11, "bold"))
        style.map("Accent.TButton",
                  background=[("active", self.accent_color), ("!active", "#313244")],
                  foreground=[("active", self.bg_color), ("!active", self.fg_color)])
        
        style.configure("Detect.TButton", font=("Helvetica", 12, "bold"))
        style.map("Detect.TButton",
                  background=[("active", self.success_color), ("!active", "#313244")],
                  foreground=[("active", self.bg_color), ("!active", self.fg_color)])
    
    def _build_header(self):
        """Build header section."""
        header = tk.Frame(self.root, bg=self.bg_color)
        header.pack(fill=tk.X, padx=20, pady=(20, 10))
        
        title = tk.Label(header, text="🎬 Subtitle & Logo Detector",
                        font=("Helvetica", 22, "bold"),
                        fg=self.accent_color, bg=self.bg_color)
        title.pack()
        
        subtitle = tk.Label(header, text="Detect burned-in subtitles and logos in video files",
                          font=("Helvetica", 10),
                          fg=self.fg_color, bg=self.bg_color)
        subtitle.pack()
    
    def _build_file_selection(self):
        """Build file selection section."""
        file_frame = tk.LabelFrame(self.root, text="📁 Select Video File",
                                   bg=self.bg_color, fg=self.accent_color,
                                   font=("Helvetica", 11, "bold"),
                                   padx=15, pady=10)
        file_frame.pack(fill=tk.X, padx=20, pady=(10, 5))
        
        # Video file
        video_row = tk.Frame(file_frame, bg=self.bg_color)
        video_row.pack(fill=tk.X, pady=5)
        
        tk.Label(video_row, text="Video:", width=12, anchor='w',
                bg=self.bg_color, fg=self.fg_color).pack(side=tk.LEFT)
        
        tk.Entry(video_row, textvariable=self.video_path, width=50,
                bg="#313244", fg=self.fg_color,
                insertbackground=self.fg_color).pack(side=tk.LEFT, padx=(0, 10))
        
        tk.Button(video_row, text="Browse", command=self.browse_video,
                 bg="#313244", fg=self.fg_color, activebackground=self.accent_color,
                 relief=tk.FLAT, padx=15).pack(side=tk.LEFT)
        
        # Logo templates (optional)
        logo_row = tk.Frame(file_frame, bg=self.bg_color)
        logo_row.pack(fill=tk.X, pady=5)
        
        tk.Label(logo_row, text="Logo Templates:", width=12, anchor='w',
                bg=self.bg_color, fg=self.fg_color).pack(side=tk.LEFT)
        
        tk.Entry(logo_row, textvariable=self.logo_templates_path, width=50,
                bg="#313244", fg=self.fg_color,
                insertbackground=self.fg_color).pack(side=tk.LEFT, padx=(0, 10))
        
        tk.Button(logo_row, text="Browse", command=self.browse_logos,
                 bg="#313244", fg=self.fg_color, activebackground=self.accent_color,
                 relief=tk.FLAT, padx=15).pack(side=tk.LEFT)
        
        tk.Label(file_frame, text="(Leave empty if no logo templates)", 
                font=("Helvetica", 8), bg=self.bg_color, fg="#6c7086").pack(anchor='e')
    
    def _build_options(self):
        """Build options section."""
        opt_frame = tk.LabelFrame(self.root, text="⚙️ Analysis Options",
                                  bg=self.bg_color, fg=self.accent_color,
                                  font=("Helvetica", 11, "bold"),
                                  padx=15, pady=10)
        opt_frame.pack(fill=tk.X, padx=20, pady=(10, 5))
        
        # Sample rate
        sr_row = tk.Frame(opt_frame, bg=self.bg_color)
        sr_row.pack(fill=tk.X, pady=3)
        
        tk.Label(sr_row, text="Sample Rate:", width=15, anchor='w',
                bg=self.bg_color, fg=self.fg_color).pack(side=tk.LEFT)
        
        ttk.Scale(sr_row, from_=1, to=30, variable=self.sample_rate,
                 command=lambda v: self.sample_rate.set(int(float(v)))).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
        
        tk.Label(sr_row, textvariable=tk.StringVar(value="1 = every frame, 30 = fast"),
                font=("Helvetica", 8), bg=self.bg_color, fg="#6c7086").pack(side=tk.RIGHT)
        
        self.sample_label = tk.Label(sr_row, text="5", width=3,
                                     bg=self.bg_color, fg=self.accent_color, font=("Helvetica", 10, "bold"))
        self.sample_label.pack(side=tk.LEFT, padx=(5, 10))
        self.sample_rate.trace_add('write', lambda *args: self._update_sample_label())
        
        # Confidence threshold
        ct_row = tk.Frame(opt_frame, bg=self.bg_color)
        ct_row.pack(fill=tk.X, pady=3)
        
        tk.Label(ct_row, text="Confidence:", width=15, anchor='w',
                bg=self.bg_color, fg=self.fg_color).pack(side=tk.LEFT)
        
        ttk.Scale(ct_row, from_=0.3, to=0.95, variable=self.confidence_threshold,
                 command=lambda v: self.confidence_threshold.set(round(float(v), 2))).pack(
                     side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
        
        self.confidence_label = tk.Label(ct_row, text="0.60", width=5,
                                        bg=self.bg_color, fg=self.accent_color, font=("Helvetica", 10, "bold"))
        self.confidence_label.pack(side=tk.LEFT, padx=(5, 10))
        self.confidence_threshold.trace_add('write', lambda *args: self._update_confidence_label())
    
    def _update_sample_label(self):
        self.sample_label.config(text=str(self.sample_rate.get()))
    
    def _update_confidence_label(self):
        self.confidence_label.config(text=f"{self.confidence_threshold.get():.2f}")
    
    def _build_control_buttons(self):
        """Build control buttons."""
        btn_frame = tk.Frame(self.root, bg=self.bg_color)
        btn_frame.pack(fill=tk.X, padx=20, pady=10)
        
        self.analyze_btn = tk.Button(btn_frame, text="🔍 Start Analysis",
                                     command=self.start_analysis,
                                     font=("Helvetica", 13, "bold"),
                                     bg=self.success_color, fg=self.bg_color,
                                     activebackground="#a6e3a1", relief=tk.FLAT,
                                     padx=30, pady=12, cursor="hand2")
        self.analyze_btn.pack(side=tk.LEFT)
        
        self.save_btn = tk.Button(btn_frame, text="💾 Save Report",
                                   command=self.save_report,
                                   font=("Helvetica", 11),
                                   bg="#313244", fg=self.fg_color,
                                   activebackground=self.accent_color, relief=tk.FLAT,
                                   padx=20, pady=12, state='disabled', cursor="hand2")
        self.save_btn.pack(side=tk.LEFT, padx=(10, 0))
        
        self.clear_btn = tk.Button(btn_frame, text="🗑️ Clear",
                                   command=self.clear_results,
                                   font=("Helvetica", 11),
                                   bg="#313244", fg=self.fg_color,
                                   activebackground=self.error_color, relief=tk.FLAT,
                                   padx=20, pady=12, cursor="hand2")
        self.clear_btn.pack(side=tk.RIGHT)
    
    def _build_results_area(self):
        """Build results display area."""
        results_frame = tk.LabelFrame(self.root, text="📊 Detection Results",
                                      bg=self.bg_color, fg=self.accent_color,
                                      font=("Helvetica", 11, "bold"),
                                      padx=15, pady=10)
        results_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=(10, 5))
        
        # Summary cards
        self.summary_frame = tk.Frame(results_frame, bg=self.bg_color)
        self.summary_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Subtitle status card
        self.sub_card = self._make_status_card(self.summary_frame, "📝 Subtitles", "Waiting...", self.fg_color)
        self.sub_card.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        
        # Logo status card
        self.logo_card = self._make_status_card(self.summary_frame, "🖼️ Logos", "Waiting...", self.fg_color)
        self.logo_card.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(5, 0))
        
        # Progress bar
        self.progress = ttk.Progressbar(results_frame, mode='indeterminate')
        self.progress.pack(fill=tk.X, pady=(0, 10))
        
        # Results text area
        self.results_text = scrolledtext.ScrolledText(results_frame,
                                                       font=("Consolas", 10),
                                                       bg="#11111b", fg=self.fg_color,
                                                       insertbackground=self.accent_color,
                                                       relief=tk.FLAT,
                                                       padx=10, pady=10,
                                                       height=15)
        self.results_text.pack(fill=tk.BOTH, expand=True)
        
        # Configure text tags
        self.results_text.tag_config("header", foreground=self.accent_color, font=("Consolas", 11, "bold"))
        self.results_text.tag_config("success", foreground=self.success_color)
        self.results_text.tag_config("error", foreground=self.error_color)
        self.results_text.tag_config("warning", foreground=self.warning_color)
        self.results_text.tag_config("info", foreground="#89dceb")
    
    def _make_status_card(self, parent, title, text, color):
        """Create a status card widget."""
        card = tk.Frame(parent, bg="#313244", relief=tk.RAISED, bd=1)
        card.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2, pady=2)
        
        tk.Label(card, text=title, font=("Helvetica", 9, "bold"),
                bg="#313244", fg=self.accent_color).pack(pady=(8, 2))
        
        status_label = tk.Label(card, text=text, font=("Helvetica", 10, "bold"),
                               bg="#313244", fg=color)
        status_label.pack(pady=(0, 8))
        
        card.status_label = status_label
        return card
    
    def _build_status_bar(self):
        """Build status bar."""
        self.status_bar = tk.Label(self.root, text="Ready",
                                   bd=1, relief=tk.SUNKEN,
                                   font=("Helvetica", 9),
                                   bg="#313244", fg=self.fg_color,
                                   anchor='w')
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)
    
    def browse_video(self):
        """Open file dialog for video selection."""
        filename = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.webm"),
                ("All files", "*.*")
            ]
        )
        if filename:
            self.video_path.set(filename)
            self.status_bar.config(text=f"Selected: {Path(filename).name}")
    
    def browse_logos(self):
        """Open directory dialog for logo templates."""
        dirname = filedialog.askdirectory(
            title="Select Logo Templates Folder"
        )
        if dirname:
            self.logo_templates_path.set(dirname)
            self.status_bar.config(text=f"Logo folder: {dirname}")
    
    def start_analysis(self):
        """Start video analysis in background thread."""
        if self.is_analyzing:
            return
        
        if not self.video_path.get():
            messagebox.showerror("Error", "Please select a video file first!")
            return
        
        if not Path(self.video_path.get()).exists():
            messagebox.showerror("Error", f"Video file not found:\n{self.video_path.get()}")
            return
        
        self.is_analyzing = True
        self.analyze_btn.config(state='disabled', text="⏳ Analyzing...")
        self.results_text.delete(1.0, tk.END)
        self._set_status("Analyzing...", "warning")
        
        # Update cards to show analyzing
        self.sub_card.status_label.config(text="Analyzing...", fg=self.warning_color)
        self.logo_card.status_label.config(text="Analyzing...", fg=self.warning_color)
        
        # Start progress bar
        self.progress.start(10)
        
        # Run analysis in background thread
        thread = threading.Thread(target=self._run_analysis, daemon=True)
        thread.start()
    
    def _run_analysis(self):
        """Run analysis (called in background thread)."""
        try:
            detector = SubtitleLogoDetector(
                logo_templates_path=self.logo_templates_path.get() or None,
                confidence_threshold=self.confidence_threshold.get()
            )
            
            self.result = detector.analyze_video(
                self.video_path.get(),
                sample_rate=self.sample_rate.get()
            )
            
            # Update UI in main thread
            self.root.after(0, self._display_results)
            
        except Exception as e:
            self.root.after(0, lambda: self._show_error(str(e)))
    
    def _display_results(self):
        """Display analysis results."""
        self.is_analyzing = False
        self.progress.stop()
        self.analyze_btn.config(state='normal', text="🔍 Start Analysis")
        
        if not self.result:
            self._set_status("Analysis failed", "error")
            return
        
        # Update status cards
        if self.result.has_subtitles:
            sub_text = f"YES ✅\n({len(self.result.subtitle_regions)} hits)"
            sub_color = self.error_color
        else:
            sub_text = "Not Found ✅"
            sub_color = self.success_color
        self.sub_card.status_label.config(text=sub_text, fg=sub_color)
        
        if self.result.has_logos:
            logo_text = f"YES ⚠️\n({len(self.result.logo_regions)} hits)"
            logo_color = self.warning_color
        else:
            logo_text = "Not Found ✅"
            logo_color = self.success_color
        self.logo_card.status_label.config(text=logo_text, fg=logo_color)
        
        # Build results text
        text = self.results_text
        text.delete(1.0, tk.END)
        
        # Header
        text.insert(tk.END, "="*60 + "\n", "header")
        text.insert(tk.END, "📋 DETECTION REPORT\n\n", "header")
        
        # Video info
        text.insert(tk.END, f"🎬 File: {Path(self.result.video_path).name}\n")
        text.insert(tk.END, f"   Duration: {self.result.duration_seconds:.1f}s\n")
        text.insert(tk.END, f"   Resolution: {self.result.resolution[0]}x{self.result.resolution[1]}\n")
        text.insert(tk.END, f"   Frames analyzed: {self.result.analyzed_frames} of {self.result.total_frames}\n\n")
        
        text.insert(tk.END, "-"*60 + "\n")
        
        # Subtitles
        if self.result.has_subtitles:
            text.insert(tk.END, "\n📝 BURNED-IN SUBTITLES: YES ❌\n", "error")
            text.insert(tk.END, f"   Detected in {len(self.result.subtitle_regions)} frames\n")
            if self.result.subtitle_regions:
                sample = self.result.subtitle_regions[0]
                text.insert(tk.END, f"   Sample bbox: {sample.bbox}, confidence: {sample.confidence:.2f}\n")
        else:
            text.insert(tk.END, "\n📝 BURNED-IN SUBTITLES: Not detected ✅\n", "success")
        
        # Logos
        if self.result.has_logos:
            text.insert(tk.END, "\n🖼️ LOGOS: DETECTED ⚠️\n", "warning")
            text.insert(tk.END, f"   Found {len(self.result.logo_regions)} instances\n")
            unique = len(set(r.description for r in self.result.logo_regions))
            text.insert(tk.END, f"   Unique logos: {unique}\n")
        else:
            text.insert(tk.END, "\n🖼️ LOGOS: Not detected ✅\n", "success")
        
        # Recommendations
        text.insert(tk.END, "\n" + "-"*60 + "\n")
        text.insert(tk.END, "\n💡 RECOMMENDATIONS\n\n", "header")
        
        for rec in self.result.recommendations:
            color_tag = "error" if "⚠️" in rec else "success" if "✅" in rec else "info"
            text.insert(tk.END, f"  {rec}\n\n", color_tag)
        
        text.insert(tk.END, "="*60 + "\n", "header")
        
        # Enable save button
        self.save_btn.config(state='normal')
        
        # Update status
        if self.result.has_subtitles or self.result.has_logos:
            self._set_status("Analysis complete - Issues found!", "warning")
        else:
            self._set_status("Analysis complete - Video is clean!", "success")
    
    def _show_error(self, message):
        """Show error message."""
        self.is_analyzing = False
        self.progress.stop()
        self.analyze_btn.config(state='normal', text="🔍 Start Analysis")
        self._set_status(f"Error: {message}", "error")
        messagebox.showerror("Analysis Error", message)
        
        self.sub_card.status_label.config(text="Error", fg=self.error_color)
        self.logo_card.status_label.config(text="Error", fg=self.error_color)
    
    def save_report(self):
        """Save report to JSON file."""
        if not self.result:
            messagebox.showwarning("No Data", "Run analysis first before saving.")
            return
        
        filename = filedialog.asksaveasfilename(
            title="Save Detection Report",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            initialfile=f"detection_{Path(self.result.video_path).stem}.json"
        )
        
        if filename:
            try:
                # Build report data
                report = {
                    'video_path': self.result.video_path,
                    'video_name': Path(self.result.video_path).name,
                    'duration_seconds': self.result.duration_seconds,
                    'resolution': {
                        'width': self.result.resolution[0],
                        'height': self.result.resolution[1]
                    },
                    'total_frames': self.result.total_frames,
                    'analyzed_frames': self.result.analyzed_frames,
                    'detections': {
                        'has_burned_in_subtitles': self.result.has_subtitles,
                        'subtitle_detection_count': len(self.result.subtitle_regions),
                        'has_logos': self.result.has_logos,
                        'logo_detection_count': len(self.result.logo_regions),
                    },
                    'recommendations': self.result.recommendations,
                }
                
                with open(filename, 'w') as f:
                    json.dump(report, f, indent=2)
                
                self._set_status(f"Report saved to {filename}", "success")
                messagebox.showinfo("Saved", f"Report saved to:\n{filename}")
                
            except Exception as e:
                messagebox.showerror("Save Error", str(e))
    
    def clear_results(self):
        """Clear all results."""
        self.result = None
        self.results_text.delete(1.0, tk.END)
        self.sub_card.status_label.config(text="Waiting...", fg=self.fg_color)
        self.logo_card.status_label.config(text="Waiting...", fg=self.fg_color)
        self.save_btn.config(state='disabled')
        self._set_status("Ready", "info")
    
    def _set_status(self, message, level="info"):
        """Set status bar message with color."""
        colors = {
            "info": self.fg_color,
            "success": self.success_color,
            "warning": self.warning_color,
            "error": self.error_color
        }
        self.status_bar.config(text=message, fg=colors.get(level, self.fg_color))


def main():
    """Main entry point."""
    if not GUI_AVAILABLE:
        print("\n⚠️ GUI not available. Please install tkinter and pillow:")
        print("   pip install pillow")
        print("\nOr run CLI version:")
        print("   python3 run.py <video_file>")
        return
    
    root = tk.Tk()
    app = DetectionGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()