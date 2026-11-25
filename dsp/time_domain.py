import numpy as np

def reverse(x):
    return x[::-1]

def change_speed(x, factor):
    old_idx = np.arange(len(x))
    new_idx = np.arange(0, len(x), factor)

    if x.ndim == 1:
        return np.interp(new_idx, old_idx, x)
    else:
        x_left = np.interp(new_idx, old_idx, x[:,0])
        x_right = np.interp(new_idx, old_idx, x[:, 1])
        return np.column_stack((x_left, x_right))
if __name__ == "__main__":
    import os
    from audio.engine import load_wav, save_wav

    input_path = os.path.expanduser("~/Downloads/sample-12s.wav")
    fs, data = load_wav(input_path)
    print(f"Gốc: shape={data.shape} | thời lượng={len(data)/fs:.2f}s")

    # 1. Kiểm thử hàm đảo ngược thời gian
    rev_data = reverse(data)
    out_rev = os.path.expanduser("~/Downloads/out_reverse.wav")
    save_wav(out_rev, fs, rev_data)
    print(f"Reverse: shape={rev_data.shape} | thời lượng={len(rev_data)/fs:.2f}s")

    # 2. Kiểm thử hàm thay đổi tốc độ (Tăng tốc 1.5x và Giảm tốc 0.75x)
    fast_data = change_speed(data, factor=1.5)
    out_fast = os.path.expanduser("~/Downloads/out_fast.wav")
    save_wav(out_fast, fs, fast_data)
    print(f"Fast (1.5x): shape={fast_data.shape} | thời lượng={len(fast_data)/fs:.2f}s")

    slow_data = change_speed(data, factor=0.75)
    out_slow = os.path.expanduser("~/Downloads/out_slow.wav")
    save_wav(out_slow, fs, slow_data)
    print(f"Slow (0.75x): shape={slow_data.shape} | thời lượng={len(slow_data)/fs:.2f}s")