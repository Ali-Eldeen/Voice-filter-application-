import sys
import numpy as np
import soundfile as sf
import sounddevice as sd
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QSlider, QPushButton, 
                             QFileDialog, QGroupBox, QComboBox)
from PyQt5.QtCore import Qt
from scipy import signal


class VoiceFilterApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Advanced Voice Filter")
        self.setGeometry(100, 100, 800, 600)
        
        # Audio data
        self.original_audio = None
        self.modified_audio = None
        self.sample_rate = 44100
        self.is_playing = False
        self.current_playback = None
        
        self.init_ui()
        
    def init_ui(self):
        main_widget = QWidget()
        main_layout = QVBoxLayout()
        
        # File controls
        file_group = QGroupBox("File Operations")
        file_layout = QHBoxLayout()
        
        self.load_button = QPushButton("Load Audio")
        self.load_button.clicked.connect(self.load_audio)
        file_layout.addWidget(self.load_button)
        
        self.save_button = QPushButton("Save Audio")
        self.save_button.clicked.connect(self.save_audio)
        self.save_button.setEnabled(False)
        file_layout.addWidget(self.save_button)
        
        self.play_original_button = QPushButton("Play Original")
        self.play_original_button.clicked.connect(self.play_original)
        self.play_original_button.setEnabled(False)
        file_layout.addWidget(self.play_original_button)
        
        self.play_modified_button = QPushButton("Play Modified")
        self.play_modified_button.clicked.connect(self.play_modified)
        self.play_modified_button.setEnabled(False)
        file_layout.addWidget(self.play_modified_button)
        
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self.stop_audio)
        self.stop_button.setEnabled(False)
        file_layout.addWidget(self.stop_button)
        
        file_group.setLayout(file_layout)
        main_layout.addWidget(file_group)
        
        # Filter selection
        filter_group = QGroupBox("Filter Selection")
        filter_layout = QVBoxLayout()
        
        self.filter_combo = QComboBox()
        self.filter_combo.addItems(["Pitch Shift", "Time Stretch", "Equalization", "Noise Reduction"])
        self.filter_combo.currentIndexChanged.connect(self.update_filter_controls)
        filter_layout.addWidget(self.filter_combo)
        
        filter_group.setLayout(filter_layout)
        main_layout.addWidget(filter_group)
        
        # Filter controls
        self.filter_controls = QGroupBox("Filter Parameters")
        self.filter_controls_layout = QVBoxLayout()
        self.filter_controls.setLayout(self.filter_controls_layout)
        main_layout.addWidget(self.filter_controls)
        
        self.init_pitch_shift_controls()
        
        # Apply button
        self.apply_button = QPushButton("Apply Filter")
        self.apply_button.clicked.connect(self.apply_filter)
        self.apply_button.setEnabled(False)
        main_layout.addWidget(self.apply_button)
        
        main_widget.setLayout(main_layout)
        self.setCentralWidget(main_widget)
    
    def init_pitch_shift_controls(self):
        self.clear_filter_controls()
        self.pitch_shift_label = QLabel("Pitch Shift (semitones): 0")
        self.pitch_shift_slider = QSlider(Qt.Horizontal)
        self.pitch_shift_slider.setRange(-12, 12)
        self.pitch_shift_slider.setValue(0)
        self.pitch_shift_slider.valueChanged.connect(
            lambda: self.pitch_shift_label.setText(f"Pitch Shift (semitones): {self.pitch_shift_slider.value()}")
        )
        self.filter_controls_layout.addWidget(self.pitch_shift_label)
        self.filter_controls_layout.addWidget(self.pitch_shift_slider)
    
    def init_time_stretch_controls(self):
        self.clear_filter_controls()
        self.time_stretch_label = QLabel("Time Stretch Factor: 1.0")
        self.time_stretch_slider = QSlider(Qt.Horizontal)
        self.time_stretch_slider.setRange(50, 200)
        self.time_stretch_slider.setValue(100)
        self.time_stretch_slider.valueChanged.connect(
            lambda: self.time_stretch_label.setText(f"Time Stretch Factor: {self.time_stretch_slider.value()/100:.2f}")
        )
        self.filter_controls_layout.addWidget(self.time_stretch_label)
        self.filter_controls_layout.addWidget(self.time_stretch_slider)
    
    def init_equalization_controls(self):
        self.clear_filter_controls()
        self.low_freq_label = QLabel("Low Frequency Gain (dB): 0")
        self.low_freq_slider = QSlider(Qt.Horizontal)
        self.low_freq_slider.setRange(-20, 20)
        self.low_freq_slider.setValue(0)
        self.low_freq_slider.valueChanged.connect(
            lambda: self.low_freq_label.setText(f"Low Frequency Gain (dB): {self.low_freq_slider.value()}")
        )
        
        self.mid_freq_label = QLabel("Mid Frequency Gain (dB): 0")
        self.mid_freq_slider = QSlider(Qt.Horizontal)
        self.mid_freq_slider.setRange(-20, 20)
        self.mid_freq_slider.setValue(0)
        self.mid_freq_slider.valueChanged.connect(
            lambda: self.mid_freq_label.setText(f"Mid Frequency Gain (dB): {self.mid_freq_slider.value()}")
        )
        
        self.high_freq_label = QLabel("High Frequency Gain (dB): 0")
        self.high_freq_slider = QSlider(Qt.Horizontal)
        self.high_freq_slider.setRange(-20, 20)
        self.high_freq_slider.setValue(0)
        self.high_freq_slider.valueChanged.connect(
            lambda: self.high_freq_label.setText(f"High Frequency Gain (dB): {self.high_freq_slider.value()}")
        )
        
        self.filter_controls_layout.addWidget(self.low_freq_label)
        self.filter_controls_layout.addWidget(self.low_freq_slider)
        self.filter_controls_layout.addWidget(self.mid_freq_label)
        self.filter_controls_layout.addWidget(self.mid_freq_slider)
        self.filter_controls_layout.addWidget(self.high_freq_label)
        self.filter_controls_layout.addWidget(self.high_freq_slider)
    
    def init_noise_reduction_controls(self):
        self.clear_filter_controls()
        self.noise_reduction_label = QLabel("Noise Reduction Strength: 0.5")
        self.noise_reduction_slider = QSlider(Qt.Horizontal)
        self.noise_reduction_slider.setRange(1, 10)
        self.noise_reduction_slider.setValue(5)
        self.noise_reduction_slider.valueChanged.connect(
            lambda: self.noise_reduction_label.setText(f"Noise Reduction Strength: {self.noise_reduction_slider.value()/10:.1f}")
        )
        self.filter_controls_layout.addWidget(self.noise_reduction_label)
        self.filter_controls_layout.addWidget(self.noise_reduction_slider)
    
    def clear_filter_controls(self):
        while self.filter_controls_layout.count():
            child = self.filter_controls_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()
    
    def update_filter_controls(self):
        current_filter = self.filter_combo.currentText()
        if current_filter == "Pitch Shift":
            self.init_pitch_shift_controls()
        elif current_filter == "Time Stretch":
            self.init_time_stretch_controls()
        elif current_filter == "Equalization":
            self.init_equalization_controls()
        elif current_filter == "Noise Reduction":
            self.init_noise_reduction_controls()
    
    def load_audio(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open Audio File", "", 
            "Audio Files (*.wav *.mp3 *.ogg *.flac *.aiff *.aif)"
        )
        
        if file_path:
            try:
                self.original_audio, self.sample_rate = sf.read(file_path)
                if len(self.original_audio.shape) > 1:
                    self.original_audio = np.mean(self.original_audio, axis=1)
                self.modified_audio = self.original_audio.copy()
                
                self.play_original_button.setEnabled(True)
                self.play_modified_button.setEnabled(True)
                self.apply_button.setEnabled(True)
                self.save_button.setEnabled(True)
                
            except Exception as e:
                print(f"Error loading audio: {e}")
    
    def save_audio(self):
        if self.modified_audio is not None:
            file_path, selected_filter = QFileDialog.getSaveFileName(
                self, "Save Audio File", "",
                "WAV (*.wav);;FLAC (*.flac);;OGG (*.ogg);;AIFF (*.aiff);;MP3 (*.mp3)"
            )
            
            if file_path:
                try:
                    format_map = {
                        "WAV (*.wav)": "WAV",
                        "FLAC (*.flac)": "FLAC",
                        "OGG (*.ogg)": "OGG",
                        "AIFF (*.aiff)": "AIFF",
                        "MP3 (*.mp3)": "MP3"
                    }
                    file_format = format_map.get(selected_filter, "WAV")
                    
                    # Ensure proper extension
                    if not file_path.lower().endswith(f".{file_format.lower()}"):
                        file_path = f"{file_path}.{file_format.lower()}"
                    
                    sf.write(file_path, self.modified_audio, self.sample_rate, format=file_format)
                except Exception as e:
                    print(f"Error saving audio: {e}")
    
    def play_original(self):
        if self.original_audio is not None:
            self.stop_audio()
            self.is_playing = True
            self.stop_button.setEnabled(True)
            self.current_playback = sd.play(self.original_audio, self.sample_rate)
    
    def play_modified(self):
        if self.modified_audio is not None:
            self.stop_audio()
            self.is_playing = True
            self.stop_button.setEnabled(True)
            self.current_playback = sd.play(self.modified_audio, self.sample_rate)
    
    def stop_audio(self):
        if self.is_playing:
            sd.stop()
            self.current_playback = None
            self.is_playing = False
            self.stop_button.setEnabled(False)
    
    def apply_filter(self):
        if self.original_audio is None:
            return
        
        current_filter = self.filter_combo.currentText()
        
        if current_filter == "Pitch Shift":
            self.apply_pitch_shift()
        elif current_filter == "Time Stretch":
            self.apply_time_stretch()
        elif current_filter == "Equalization":
            self.apply_equalization()
        elif current_filter == "Noise Reduction":
            self.apply_noise_reduction()
        
        self.play_modified_button.setEnabled(True)
    
    def apply_pitch_shift(self):
        semitones = self.pitch_shift_slider.value()
        pitch_factor = 2.0 ** (semitones / 12.0)
        self.modified_audio = np.interp(
            np.arange(0, len(self.original_audio), pitch_factor),
            np.arange(0, len(self.original_audio)),
            self.original_audio
        )
    
    def apply_time_stretch(self):
        stretch_factor = self.time_stretch_slider.value() / 100.0
        n_fft = 2048
        hop_length = n_fft // 4
        
        # Phase vocoder implementation
        stft = []
        for i in range(0, len(self.original_audio)-n_fft, hop_length):
            frame = self.original_audio[i:i+n_fft]
            stft.append(np.fft.rfft(frame))
        
        new_hop_length = int(hop_length / stretch_factor)
        output_length = int(len(self.original_audio) / stretch_factor)
        output_signal = np.zeros(output_length + n_fft)
        
        for i, frame in enumerate(stft):
            start = i * new_hop_length
            output_signal[start:start+n_fft] += np.fft.irfft(frame, n=n_fft)
        
        self.modified_audio = output_signal[:output_length]
        self.modified_audio /= np.max(np.abs(self.modified_audio))
    
    def apply_equalization(self):
        # Convert dB to linear gain
        low_gain = 10 ** (self.low_freq_slider.value() / 20.0)
        mid_gain = 10 ** (self.mid_freq_slider.value() / 20.0)
        high_gain = 10 ** (self.high_freq_slider.value() / 20.0)
        
        # Design filters
        nyquist = 0.5 * self.sample_rate
        b_low, a_low = signal.butter(2, 300/nyquist, 'low')
        b_mid, a_mid = signal.butter(2, [300/nyquist, 3000/nyquist], 'band')
        b_high, a_high = signal.butter(2, 3000/nyquist, 'high')
        
        # Apply filters
        low = signal.lfilter(b_low, a_low, self.original_audio) * low_gain
        mid = signal.lfilter(b_mid, a_mid, self.original_audio) * mid_gain
        high = signal.lfilter(b_high, a_high, self.original_audio) * high_gain
        
        self.modified_audio = (low + mid + high)
        self.modified_audio /= np.max(np.abs(self.modified_audio))
    
    def apply_noise_reduction(self):
        strength = self.noise_reduction_slider.value() / 10.0
        n_fft = 2048
        hop_length = n_fft // 4
        
        # Spectral subtraction
        stft = []
        for i in range(0, len(self.original_audio)-n_fft, hop_length):
            frame = self.original_audio[i:i+n_fft]
            stft.append(np.fft.rfft(frame))
        
        noise_profile = np.mean(np.abs(stft[:5]), axis=0)
        
        output_signal = np.zeros(len(self.original_audio))
        for i, frame in enumerate(stft):
            magnitude = np.abs(frame)
            phase = np.angle(frame)
            magnitude = np.maximum(magnitude - strength*noise_profile, 0)
            reconstructed = magnitude * np.exp(1j * phase)
            
            start = i * hop_length
            output_signal[start:start+n_fft] += np.fft.irfft(reconstructed, n=n_fft)
        
        self.modified_audio = output_signal / np.max(np.abs(output_signal))


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = VoiceFilterApp()
    window.show()
    sys.exit(app.exec_())