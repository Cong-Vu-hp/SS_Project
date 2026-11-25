import os
import numpy as np
import scipy.io.wavfile
def load_wav(filepath):
    fs, raw_data = scipy.io.wavfile.read(filepath)

    if raw_data.dtype == np.int16:
        data = raw_data.astype(np.float32)
        data /= 32768.0 
    elif raw_data.dtype == np.int32:
        data = raw_data.astype(np.float32) 
        data /= 2147483648.0
    elif raw_data.dtype == np.uint8:
        data = raw_data.astype(np.float32)
        data = (data - 128.0)/ 128.0
    elif raw_data.dtype in (np.float32, np.float64): 
        data = raw_data.astype(np.float32)
    else: 
        raise ValueError(f"Chưa hỗ trợ kiểu dữ liệu: {raw_data.dtype}")
    return fs, data
    
def save_wav(filepath, fs, data):
    clipped = np.clip(data, -1.0, 1.0)
    clipped *= 32767.0
    clipped = clipped.astype(np.int16)
    scipy.io.wavfile.write(filepath, fs, clipped)

if __name__ == "__main__":
    # Tự động lấy đường dẫn chuẩn tới thư mục Downloads trên Ubuntu
    input_path = os.path.expanduser("~/Downloads/file_example_WAV_1MG.wav")
    output_path = os.path.expanduser("~/Downloads/test_output.wav")

    # 1. Thử nghiệm đọc và chuẩn hóa
    fs, data = load_wav(input_path)

    print("=== KẾT QUẢ KIỂM TRA LOAD_WAV ===")
    print(f"Tần số lấy mẫu (fs): {fs} Hz")
    print(f"Kích thước mảng (shape): {data.shape}")
    print(f"Kiểu dữ liệu (dtype): {data.dtype}")
    print(f"Biên độ Min / Max: [{np.min(data):.4f}, {np.max(data):.4f}]")
    print(f"Thời lượng file: {len(data) / fs:.2f} giây")

    # 2. Thử nghiệm xuất ngược ra file .wav mới
    save_wav(output_path, fs, data)
    print(f"\nĐã xuất file kiểm thử thành công tại: {output_path}")

