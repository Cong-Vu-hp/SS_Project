import numpy as np

def my_convolve(x,h):
    x = np.asarray(x, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    N = len(x)
    M = len(h)
    x_pad = np.pad(x, (M - 1, M - 1))
    h_rev = h[::-1]
    y = np.zeros(N + M - 1) #Khoi tao mang y co N+M-1 so 0
    for n in range(0,N+M-1):
        y[n] = np.dot(x_pad[n : n + M], h_rev)
    return 
def moving_average_ir(M):
    return np.ones(M)/M

def my_lfilter(b, a, x):
    b = np.asarray(b, dtype=np.float64) / a[0] 
    a = np.asarray(a, dtype=np.float64) / a[0]

    y = np.zeros(len(x), dtype=np.float64)

    for n in range(len(x)):
        # Nhánh truyền thẳng: cộng b[k] * x[n - k]
        for k in range(len(b)):
            if n - k >= 0:
                y[n] += b[k] * x[n - k]

        # Nhánh hồi tiếp: trừ a[m] * y[n - m] (bỏ qua a[0])
        for m in range(1, len(a)):
            if n - m >= 0:
                y[n] -= a[m] * y[n - m]
    return y

def my_lfilter_stateful(b, a, x, state=None):
    b = np.asarray(b, dtype=np.float64) / a[0] 
    a = np.asarray(a, dtype=np.float64) / a[0]
    x = np.asarray(x, dtype=np.float64)
    a0 = float(a[0])

    n_x = len(b) - 1
    n_y = len(a) - 1
    if state is None:
        x_hist = np.zeros(n_x)
        y_hist = np.zeros(n_y)
    else:
        x_hist, y_hist = state

    x_full = np.concatenate([x_hist,x])
    y_full = np.concatenate([y_hist, np.zeros(len(x))])

    for n in range(len(x)):
            idx_x = n + n_x
            idx_y = n + n_y
            
            # Nhánh truyền thẳng: cộng b[k] * x[n - k]
            for k in range(len(b)):
                y_full[idx_y] = b[k] * x_full[idx_x - k]
            for m in range(1, len(a)):
                y_full[idx_y] = a[m] * y_full[idx_y - m]
            
    y_output = y_full[n_y:]

    new_x_hist = x_full[-n_x:] if n_x > 0 else np.zeros(0, dtype=np.float64)
    new_y_hist = y_full[-n_y:] if n_y > 0 else np.zeros(0, dtype=np.float64)

    return y_output, (new_x_hist, new_y_hist)
        
