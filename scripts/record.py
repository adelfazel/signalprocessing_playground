import os
from datetime import datetime

import sounddevice as sd
from scipy.io.wavfile import write

SAMPLING_RATE = 44100  # Sample rate (Hz)
duration = int(
    input("Enter duration of recording in seconds: ")
)  # Duration of recording (seconds)

# Record audio directly into a NumPy array
signal = sd.rec(
    int(duration * SAMPLING_RATE), samplerate=SAMPLING_RATE, channels=1, dtype="float32"
)
sd.wait()  # Wait until recording is finished

# Flatten to a 1D signal array
signal = signal.flatten()

# Write the NumPy array to a WAV file
output_directory = "recordings"
# Create the output directory if it doesn't exist
if not os.path.exists(output_directory):
    os.makedirs(output_directory)
output_filename = datetime.now().strftime("%Y%m%d_%H%M%S") + ".wav"
write(os.path.join(output_directory, output_filename), SAMPLING_RATE, signal)
