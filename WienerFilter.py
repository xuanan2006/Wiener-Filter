import numpy as np

def LoadSignalVector(filename):
    """
    Đọc file tín hiệu và trả về 1 vector số thực.
    - filename: tên file chứa tín hiệu
    """
    with open(filename, "r") as f:
        data = f.read().strip().split()
    return np.array([float(x) for x in data])


def ComputeAutocorrelation(inputSignalX, filterLengthM):
    """
    Tính tự tương quan (autocorrelation) γ_xx(k)

    inputSignalX : tín hiệu quan sát x(n)
    filterLengthM: độ dài bộ lọc Wiener (số hệ số h(k))

    Công thức:
        γ_xx(k) = (1/N) * Σ_{n=k → N-1} x[n] * x[n-k]
    """
    N = len(inputSignalX)
    autoValues = []

    for k in range(filterLengthM):
        s = 0.0
        for n in range(k, N):
            s += inputSignalX[n] * inputSignalX[n - k]
        autoValues.append(s / N)

    return autoValues


def ComputeCrossCorrelation(desiredSignalD, inputSignalX, filterLengthM):
    """
    Tính tương quan chéo (cross-correlation) γ_dx(k)

    desiredSignalD : tín hiệu mong muốn d(n)
    inputSignalX   : tín hiệu đầu vào x(n)
    filterLengthM  : độ dài bộ lọc

    Công thức:
        γ_dx(k) = (1/N) * Σ_{n=k → N-1} d[n] * x[n-k]
    """
    N = len(inputSignalX)
    crossValues = []

    for k in range(filterLengthM):
        s = 0.0
        for n in range(k, N):
            s += desiredSignalD[n] * inputSignalX[n - k]
        crossValues.append(s / N)

    return crossValues


def RunWienerFilter(desiredFile, inputFile, filterLengthM=3):
    """
    Chạy toàn bộ thuật toán Wiener Filter.

    Các bước:
      1. Tính γ_xx(k) (autocorrelation)
      2. Tính γ_dx(k) (cross-correlation)
      3. Xây ma trận Toeplitz R_M
      4. Giải R_M * h = γ_d
      5. Tính y(n)
      6. Tính MMSE
    """

    signalD = LoadSignalVector(desiredFile)
    signalX = LoadSignalVector(inputFile)

    if len(signalD) != len(signalX):
        print("Error: size not match")
        with open("output.txt", "w") as f:
            f.write("Error: size not match\n")
        return

    N = len(signalD)

    autoCorr = ComputeAutocorrelation(signalX, filterLengthM)
    crossCorr = ComputeCrossCorrelation(signalD, signalX, filterLengthM)

    # Xây ma trận Toeplitz R_M
    R = np.zeros((filterLengthM, filterLengthM))
    for i in range(filterLengthM):
        for j in range(filterLengthM):
            R[i, j] = autoCorr[abs(i - j)]

    gammaD = np.array(crossCorr)

    # Giải Wiener–Hopf
    optimalH = np.linalg.solve(R, gammaD)

    # Tính y(n)
    outputY = np.zeros(N)
    for n in range(N):
        for k in range(filterLengthM):
            if n - k >= 0:
                outputY[n] += optimalH[k] * signalX[n - k]

    # Tính MMSE
    error = signalD - outputY
    mmse = np.mean(error ** 2)

    # Xuất kết quả
    out = " ".join([f"{v:.4f}" for v in outputY]) + "\n" + f"{mmse:.6f}"
    print(out)

    with open("output.txt", "w") as f:
        f.write(out)

    return outputY, mmse


if __name__ == "__main__":
    RunWienerFilter("desired.txt", "input.txt", filterLengthM=3)
