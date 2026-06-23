import sys
import cv2
import datetime
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel,
                             QVBoxLayout, QHBoxLayout, QProgressBar, QFrame, QPushButton, QTextEdit)
from PyQt6.QtCore import QTimer, Qt
from PyQt6.QtGui import QImage, QPixmap, QFont
from ultralytics import YOLO


class MedicalWasteDashboard(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("BioMedical Waste Classification System v1.2")
        self.setGeometry(100, 100, 1200, 750)

        # Initialize YOLO Model
        self.model_path = r"C:\Users\Ruma Ghosh\runs\classify\train-2\weights\best.pt"
        self.model = YOLO(self.model_path)

        # Setup OpenCV Webcam parameters
        self.cap = None
        self.is_streaming = False

        self.init_ui()

        # Core Video Timer
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

        # Auto-start stream on initialization
        self.toggle_system()

    def init_ui(self):
        # Global Window Setup
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(20)

        # Enterprise Midnight Slate Palette Stylesheet
        self.setStyleSheet("""
            QMainWindow { background-color: #0b0f19; }
            QFrame { background-color: #151d30; border-radius: 12px; border: 1px solid #222f4c; }
            QLabel { color: #f8fafc; border: none; background: transparent; }
            QTextEdit { background-color: #090d16; color: #38bdf8; font-family: 'Consolas', monospace; font-size: 11px; border: 1px solid #1e293b; border-radius: 6px; }
        """)

        # ==================== LEFT ARCHITECTURE: LIVE MONITORING ====================
        left_container = QFrame()
        left_layout = QVBoxLayout(left_container)
        left_layout.setContentsMargins(15, 15, 15, 15)

        camera_title = QLabel("PRIMARY STREAM INFRASTRUCTURE")
        camera_title.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
        camera_title.setStyleSheet("color: #64748b; letter-spacing: 1.5px;")
        left_layout.addWidget(camera_title)

        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet("background-color: #090d16; border-radius: 8px; border: 1px solid #1e293b;")
        self.video_label.setMinimumSize(640, 480)
        left_layout.addWidget(self.video_label)

        # Interactive Button Action Bar
        action_bar_layout = QHBoxLayout()
        action_bar_layout.setSpacing(15)

        self.btn_toggle = QPushButton("PAUSE FEED")
        self.btn_toggle.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
        self.btn_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle.setStyleSheet("""
            QPushButton { background-color: #0284c7; color: white; border-radius: 8px; padding: 12px; border: none; }
            QPushButton:hover { background-color: #0369a1; }
            QPushButton:pressed { background-color: #075985; }
        """)
        self.btn_toggle.clicked.connect(self.toggle_system)
        action_bar_layout.addWidget(self.btn_toggle)

        self.btn_capture = QPushButton("LOG INFERENCE SNAPSHOT")
        self.btn_capture.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
        self.btn_capture.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_capture.setStyleSheet("""
            QPushButton { background-color: #1e293b; color: #e2e8f0; border-radius: 8px; padding: 12px; border: 1px solid #334155; }
            QPushButton:hover { background-color: #334155; color: white; }
            QPushButton:pressed { background-color: #0f172a; }
        """)
        self.btn_capture.clicked.connect(self.log_snapshot)
        action_bar_layout.addWidget(self.btn_capture)

        left_layout.addLayout(action_bar_layout)
        main_layout.addWidget(left_container, stretch=2)

        # ==================== RIGHT ARCHITECTURE: TELEMETRY & LOGS ====================
        right_container = QFrame()
        right_layout = QVBoxLayout(right_container)
        right_layout.setContentsMargins(20, 20, 20, 20)
        right_layout.setSpacing(15)

        telemetry_title = QLabel("REAL-TIME ANALYTICAL METRICS")
        telemetry_title.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
        telemetry_title.setStyleSheet("color: #64748b; letter-spacing: 1.5px;")
        right_layout.addWidget(telemetry_title)

        # Analytical Target Value Display Card
        value_card = QFrame()
        value_card.setStyleSheet("background-color: #090d16; border: 1px solid #1e293b; border-radius: 8px;")
        value_card_layout = QVBoxLayout(value_card)
        value_card_layout.setContentsMargins(15, 15, 15, 15)

        subtitle = QLabel("IDENTIFIED WASTE CLASS")
        subtitle.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        subtitle.setStyleSheet("color: #475569; letter-spacing: 0.5px;")
        value_card_layout.addWidget(subtitle)

        self.result_label = QLabel("SYSTEM IDLE")
        self.result_label.setFont(QFont("Segoe UI", 24, QFont.Weight.Bold))
        self.result_label.setStyleSheet("color: #38bdf8;")  # Deep corporate cyan sky
        value_card_layout.addWidget(self.result_label)
        right_layout.addWidget(value_card)

        # Dynamic Confidence Engine Meter
        conf_title = QLabel("ALGORITHMIC CONFIDENCE THRESHOLD")
        conf_title.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        conf_title.setStyleSheet("color: #475569; letter-spacing: 0.5px;")
        right_layout.addWidget(conf_title)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                background-color: #090d16; color: #f8fafc; border: 1px solid #1e293b;
                border-radius: 6px; text-align: center; font-weight: bold; font-size: 11px; height: 24px;
            }
            QProgressBar::chunk {
                background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #10b981, stop:1 #34d399);
                border-radius: 5px;
            }
        """)
        right_layout.addWidget(self.progress_bar)

        # Operational Terminal Output Logging Module
        log_title = QLabel("SYSTEM LOG CONSOLE")
        log_title.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        log_title.setStyleSheet("color: #475569; letter-spacing: 0.5px;")
        right_layout.addWidget(log_title)

        self.console_logger = QTextEdit()
        self.console_logger.setReadOnly(True)
        self.log_message("System Diagnostics Initialized successfully.")
        self.log_message("YOLOv8n-cls Model validation weights linked.")
        right_layout.addWidget(self.console_logger)

        # Corporate Footer Note
        footer_label = QLabel("Hardware Status: Core Execution Node Active\nTarget Precision Threshold: 99.8%")
        footer_label.setFont(QFont("Segoe UI", 8))
        footer_label.setStyleSheet("color: #475569; line-height: 14px;")
        right_layout.addWidget(footer_label)

        main_layout.addWidget(right_container, stretch=1)

    # ==================== CONTROLLER PARADIGMS ====================
    def log_message(self, target_string):
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        self.console_logger.append(f"[{timestamp}] > {target_string}")

    def toggle_system(self):
        if not self.is_streaming:
            self.cap = cv2.VideoCapture(0)
            if self.cap.isOpened():
                self.timer.start(33)  # Loop bound closely locked near ~30 FPS
                self.is_streaming = True
                self.btn_toggle.setText("PAUSE FEED")
                self.btn_toggle.setStyleSheet(
                    "QPushButton { background-color: #ef4444; color: white; border-radius: 8px; padding: 12px; border: none; } QPushButton:hover { background-color: #dc2626; }")
                self.log_message("Webcam capture context hook activated.")
            else:
                self.log_message("CRITICAL: Failed to initialize system video capture hardware link.")
        else:
            self.timer.stop()
            if self.cap:
                self.cap.release()
            self.is_streaming = False
            self.btn_toggle.setText("RESUME FEED")
            self.btn_toggle.setStyleSheet(
                "QPushButton { background-color: #10b981; color: white; border-radius: 8px; padding: 12px; border: none; } QPushButton:hover { background-color: #059669; }")
            self.result_label.setText("SYSTEM PAUSED")
            self.progress_bar.setValue(0)
            self.video_label.clear()
            self.log_message("Webcam capture feed suspended by user request.")

    def log_snapshot(self):
        if self.is_streaming and hasattr(self, 'current_class'):
            self.log_message(f"SNAPSHOT DETECTED: [Class: {self.current_class} | Confidence: {self.current_conf:.2f}%]")
        else:
            self.log_message("WARNING: Snapshot capture command bypassed. Reason: Feed currently inactive.")

    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            # Predict and evaluate classification frame array
            results = self.model(frame, verbose=False)

            for result in results:
                if result.probs is not None:
                    top_idx = result.probs.top1
                    self.current_class = result.names[top_idx]
                    self.current_conf = result.probs.top1conf.item() * 100

                    # Interface metrics update rules
                    self.result_label.setText(self.current_class.upper())
                    self.progress_bar.setValue(int(self.current_conf))

            # Convert spacing array to native Qt image layouts
            rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_image.shape
            bytes_per_line = ch * w

            qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
            scaled_pixmap = QPixmap.fromImage(qt_image).scaled(
                self.video_label.width(),
                self.video_label.height(),
                Qt.AspectRatioMode.KeepAspectRatio
            )
            self.video_label.setPixmap(scaled_pixmap)

    def closeEvent(self, event):
        if self.cap and self.cap.isOpened():
            self.cap.release()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MedicalWasteDashboard()
    window.show()
    sys.exit(app.exec())