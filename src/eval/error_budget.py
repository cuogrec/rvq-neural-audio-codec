"""Tách sai số đầu ra của codec tích chập thành phần do encoder-decoder và phần do RVQ.

    x - x̂ = [x - G(z)] + [G(z) - G(ẑ)] = e_AE + e_q
    1/SNR = 1/SNR_AE + 1/SNR_q + 2ρ/sqrt(SNR_AE·SNR_q)        (SNR ở thang tuyến tính)
    khi ρ ≈ 0: tỉ phần sai số do lượng tử η_q = 1 - SNR/SNR_AE

G(z) là đầu ra khi bỏ lượng tử, tức tệp utt*_nq0.wav (n_q = 0) do src/codec/eval_snqr.py ghi.
Không cần checkpoint, không cần GPU, không cần LibriSpeech: chỉ đọc results/.

Vào: results/codec_wav/<mô hình>/utt{0,1,2}_{ref,nq*}.wav, results/snqr_v4_c16.csv, snqr_v5_100k.csv, snqr_v5b.csv,
     results/train_C32_v5_100k.log
Ra:  results/error_split_wav.csv   SNR đo và dự đoán, ρ, η_q, biên độ và tương quan (trung bình 3 câu)
     results/error_budget.csv      năng lượng sai số từng phần, tính từ SNR trung bình 200 câu
     results/band_analysis.csv     độ lợi và SNR theo dải tần (trung bình 3 câu)
     results/ltas.csv              phổ công suất trung bình dài hạn: gốc, huấn luyện đồng thời, hai giai đoạn
     results/wave_excerpt.csv      đoạn 20 ms để vẽ dạng sóng
     results/train_C32_v5_100k.csv log huấn luyện dài của C32_v5, đổi sang CSV
Chạy từ gốc repo: python src/eval/error_budget.py        (cần numpy, soundfile)
"""
import csv
import math
import re
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
FS, KBPS_PER_STAGE, FRAME_RATE = 16000, 0.5, 50
NQS = [1, 2, 4, 8, 16]
JOINT, TWO_STAGE = "C32", "C32_v5b"         # cùng cỡ mạng, khác cách huấn luyện
BANDS = [(0, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000)]


def db(r):
    return 10 * math.log10(r)


def load(model, utt, tag):
    x, fs = sf.read(RES / "codec_wav" / model / f"utt{utt}_{tag}.wav", dtype="float64")
    assert fs == FS
    return x


def write(name, header, rows):
    with open(RES / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows([[f"{v:.5g}" if isinstance(v, float) else v for v in r] for r in rows])
    print(f"results/{name}: {len(rows)} dòng")


def power_spectrum(x, n=512, hop=256):
    """Phổ công suất cộng trên mọi khung (cửa sổ Hann 32 ms)."""
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::hop] * np.hanning(n)
    return (np.abs(np.fft.rfft(frames, axis=1)) ** 2).sum(0)


def split_wav():
    rows = []
    for model in sorted(p.name for p in (RES / "codec_wav").iterdir()):
        for nq in NQS:
            acc = []
            for u in range(3):
                x, y0, y = load(model, u, "ref"), load(model, u, "nq0"), load(model, u, f"nq{nq}")
                e_ae, e_q, e = x - y0, y0 - y, x - y
                px, pa, pq = x @ x, e_ae @ e_ae, e_q @ e_q
                snr, snr_ae, snr_q = db(px / (e @ e)), db(px / pa), db(px / pq)
                acc.append([snr, snr_ae, snr_q, -db(pa / px + pq / px),          # dự đoán với ρ = 0
                            (e_ae @ e_q) / math.sqrt(pa * pq), pq / (pa + pq),
                            math.sqrt((y @ y) / px), (x @ y) / math.sqrt(px * (y @ y))])
            a = np.array(acc)
            m = a.mean(0)
            rows.append([model, nq, KBPS_PER_STAGE * nq, *map(float, m[:4]), float(abs(m[0] - m[3])),
                         float(m[4]), float(abs(a[:, 4]).max()), *map(float, m[5:])])
    write("error_split_wav.csv",
          ["model", "n_q", "kbps", "snr", "snr_ae", "snr_q", "snr_pred", "abs_dev", "rho", "rho_absmax",
           "share_q", "rms_ratio", "corr"], rows)


def budget():
    """Từ SNR trung bình trên tập kiểm thử lớn (không có wav), dùng η_q = 1 - SNR/SNR_AE."""
    rows, n_files = [], 200
    # snqr_v5_100k.csv có hai khối cùng C = 32: khối đầu là C32_v4, khối sau là C32_v5 (đã sụp về im lặng)
    for name, C, file, block in [("C16_v4", 16, "snqr_v4_c16.csv", 0), ("C32_v4", 32, "snqr_v5_100k.csv", 0),
                                 ("C32_v5", 32, "snqr_v5_100k.csv", 1), ("C32_v5b", 32, "snqr_v5b.csv", 0)]:
        with open(RES / file, encoding="utf-8") as f:
            d = list(csv.DictReader(f))[17 * block:17 * (block + 1)]              # mỗi khối: n_q = 0..16
        assert [int(x["n_q"]) for x in d] == list(range(17)) and {int(x["C"]) for x in d} == {C}
        r = dict(enumerate(d))
        snr_ae = float(r[0]["snr"])
        err_ae = 10 ** (-snr_ae / 10)
        for nq in NQS:
            snr = float(r[nq]["snr"])
            err = 10 ** (-snr / 10)                                              # ||x - x̂||² / ||x||²
            H = [float(r[m]["entropy_bits"]) for m in range(1, nq + 1)]
            rows.append([name, C, n_files, nq, KBPS_PER_STAGE * nq, snr, snr_ae, err, err_ae, err - err_ae,
                         1 - err_ae / err, float(np.mean(H)), FRAME_RATE * sum(H) / 1000])
    write("error_budget.csv",
          ["model", "C", "n_files", "n_q", "kbps", "snr", "snr_ae", "err_total", "err_ae", "err_q", "share_q",
           "entropy_mean_bits", "kbps_entropy"], rows)


def bands():
    f = np.fft.rfftfreq(512, 1 / FS)
    masks = [(f >= lo) & ((f < hi) | (hi == FS // 2)) for lo, hi in BANDS]
    rows = []
    for model in ("C16", "C16_v4", "C32", "C32_v4", "C32_v5b"):
        for nq in (0, 16):
            acc = []
            for u in range(3):
                x, y = load(model, u, "ref"), load(model, u, f"nq{nq}")
                px, py, pe = power_spectrum(x), power_spectrum(y), power_spectrum(x - y)
                acc.append([[db(py[m].sum() / px[m].sum()), db(px[m].sum() / pe[m].sum()),
                             px[m].sum() / px.sum(), pe[m].sum() / pe.sum()] for m in masks])
            for (lo, hi), v in zip(BANDS, np.mean(acc, 0)):
                rows.append([model, nq, lo, hi, *map(float, v)])
    write("band_analysis.csv",
          ["model", "n_q", "f_lo", "f_hi", "gain_db", "snr_db", "signal_share", "error_share"], rows)


def ltas_and_excerpt():
    P = {k: sum(power_spectrum(load(m, u, t)) for u in range(3))
         for k, m, t in [("ref", JOINT, "ref"), ("joint", JOINT, "nq16"), ("two", TWO_STAGE, "nq16")]}
    f = np.fft.rfftfreq(512, 1 / FS) / 1000
    top = P["ref"].max()
    write("ltas.csv", ["f_khz", "ref_db", "joint_db", "two_stage_db"],
          [[float(f[i]), *(db(P[k][i] / top) for k in ("ref", "joint", "two"))] for i in range(1, len(f) - 1)])

    # Đoạn 20 ms có năng lượng lớn nhất của câu 0: chọn theo quy tắc cố định, không chọn tay.
    n = 320
    x, a, b = load(JOINT, 0, "ref"), load(JOINT, 0, "nq16"), load(TWO_STAGE, 0, "nq16")
    s = int(np.argmax(np.convolve(x ** 2, np.ones(n), "valid")))
    write("wave_excerpt.csv", ["t_ms", "ref", "joint", "two_stage"],
          [[1000 * i / FS, float(x[s + i]), float(a[s + i]), float(b[s + i])] for i in range(n)])


def train_log():
    """Mỗi dòng log: "<bước> nq=.. loss=.. l1=.. mel=.. commit=.. <giây>s"."""
    pat = re.compile(r"^(\d+) nq=(\d+) loss=(\S+) l1=(\S+) mel=(\S+) commit=(\S+) (\d+)s")
    with open(RES / "train_C32_v5_100k.log", encoding="utf-8", errors="replace") as f:
        rows = [m.groups() for m in map(pat.match, f) if m]
    # Mỗi lô dùng một n_q ngẫu nhiên nên loss dao động mạnh: vẽ kèm trung vị trượt 7 điểm (7 000 bước)
    med = [[float(np.median([float(r[k]) for r in rows[max(0, i - 3):i + 4]])) for k in (3, 5)] for i in range(len(rows))]
    write("train_C32_v5_100k.csv", ["step", "n_q", "loss", "l1", "mel", "commit", "seconds", "l1_med", "commit_med"],
          [[*r, *m] for r, m in zip(rows, med)])


if __name__ == "__main__":
    split_wav()
    budget()
    bands()
    ltas_and_excerpt()
    train_log()
