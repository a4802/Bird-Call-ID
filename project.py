from pathlib import Path
import matplotlib.pyplot as plt
import miniaudio
import numpy as np
from scipy.signal import correlate, envelope


def load_mp3(path: Path, target_samprate: int) -> tuple[np.ndarray, int]:
    """Loads an MP3 file, scaled to [-1.0, 1.0].

    Parameters
    ----------
    path : Path
        The path to the input MP3 file.
    target_samprate : int
        The targeted sample rate in Hz.

    Returns
    -------
    samples : np.ndarray
        The 1D mono audio waveform, normalized.
    sample_rate : int
        The sample rate in Hz.
    """
    if target_samprate <= 0:
        target_samprate = miniaudio.get_file_info(str(path)).sample_rate
    decoded = miniaudio.decode_file(
        str(path),
        output_format=miniaudio.SampleFormat.SIGNED16,
        nchannels=1,
        sample_rate=target_samprate,
    )
    samples = np.frombuffer(decoded.samples, dtype=np.int16).astype(np.float64)
    return samples / 32768.0, decoded.sample_rate


def denoise_audio(signal: np.ndarray, fs: int, k: int = 25) -> np.ndarray:
    """Denoises the 1D audio signal with SVD rank reduction.

    Parameters
    ----------
    signal : np.ndarray
        The 1D audio to be denoised
    fs : int
        The sampling frequency in Hz.
    k : int
        The amount of leading values to retain, set manually to 25.

    Returns
    -------
    reconstructed : np.ndarray
        The 1D audio reconstructed after denoising.
    """
    window = int(0.020 * fs)
    step = window // 4

    hwindow = np.hanning(window)

    frames = []
    for i in range(0, len(signal) - window + 1, step):
        I_prime = signal[i : i + window] * hwindow
        frames.append(I_prime)

    S = np.column_stack(frames)

    # eigen decomp
    u, s, vt = np.linalg.svd(S, full_matrices=False)
    rank = min(k, len(s))
    S_denoised = u[:, :rank] @ np.diag(s[:rank]) @ vt[:rank, :]

    reconstructed = np.zeros_like(signal)
    window_sum = np.zeros_like(signal)

    for frame_idx, i in enumerate(range(0, len(signal) - window + 1, step)):
        chunk_time = S_denoised[:, frame_idx]
        reconstructed[i : i + window] += chunk_time * hwindow
        window_sum[i : i + window] += hwindow**2

    # normalize
    nonzero = window_sum > 1e-8
    reconstructed[nonzero] /= window_sum[nonzero]
    return reconstructed


def extract_envelope(signal: np.ndarray, fs: int) -> np.ndarray:
    """Extracts the smoothed amplitude envelope,
    using scipy.signal.envelope, with a 500 Hz cutoff.

    Parameters
    ----------
    signal : np.ndarray
        The 1D audio waveform.
    fs : int
        The sampling frequency in Hz.

    Returns
    -------
    smoothed_env : np.ndarray
        The smoothed 1D amplitude envelope.
    """
    n_samples = len(signal)
    low_bin = max(1, int(500.0 * n_samples / fs))
    raw_envelope = envelope(signal, bp_in=(low_bin, None), residual=None)

    # smooth
    smooth_window = max(1, int(0.015 * fs))
    kernel = np.ones(smooth_window, dtype=np.float64) / smooth_window
    return np.convolve(raw_envelope, kernel, mode="same")


def normalize_signal(signal: np.ndarray) -> np.ndarray:
    """Normalizes the signal to a zero mean to account for volume differences.

    Parameters
    ----------
    signal : np.ndarray
        The 1D array to be normalized.

    Returns
    -------
    normalized : np.ndarray
        The array centered to a mean of zero and unit-normalized.
    """
    mean_val = float(np.mean(signal))
    centered = np.zeros_like(signal, dtype=np.float64)
    sq_sum = 0.0
    for i in range(len(signal)):
        val = float(signal[i]) - mean_val
        centered[i] = val
        sq_sum += val * val
    return centered / (float(np.sqrt(sq_sum)) + 1e-8)


def compute_similarity_scores(
    query: np.ndarray, fs: int, candidate_paths: list[Path]
) -> dict[str, float]:
    """Computes cross-correlation peak scores against candidate MP3s."""
    scores: dict[str, float] = {}
    for mp3_path in candidate_paths:
        ref, _ = load_mp3(mp3_path, target_samprate=fs)
        ref_env = extract_envelope(ref, fs)
        ref_norm = normalize_signal(ref_env)
        corr = correlate(ref_norm, query, mode="full", method="fft")
        scores[mp3_path.name] = float(np.max(np.abs(corr)) * 100)
    return scores


def plot_top_matches(scores: dict[str, float], top_n: int = 5) -> None:
    """Plots a horizontal bar chart of the top N most similar audio files."""
    top_matches = sorted(scores.items(), key=lambda item: item[1], reverse=True)[
        :top_n
    ]
    top_matches.reverse()

    names = [item[0] for item in top_matches]
    vals = [item[1] for item in top_matches]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.barh(names, vals, color="steelblue")
    bars[-1].set_color("seagreen")

    for bar, val in zip(bars, vals):
        ax.text(
            val + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}",
            va="center",
        )

    ax.set_xlim(0, 100)
    ax.set_xlabel("Similarity Score (%)")
    ax.set_title(f"Top {len(top_matches)} Most Similar Bird Files")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.show()


def main() -> None:
    base_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    audio_folder = base_dir / "Desktop" / "audio"
    input_file = audio_folder / "test(killdeercall).mp3"
    # Alternate test audios:
    # test(AmericanRobinSong).mp3
    # test(test(northernmockingbirdAlarm).mp3
    # test(northernmockingbirdcar).mp3

    candidate_files = [
        audio_folder / "Killdeer_Flight(XC1012887).mp3",
        audio_folder / "Killdeer_Call(XC1040455).mp3",
        audio_folder / "Killdeer_Alarm(XC1146761).mp3",
        audio_folder / "AmericanRobin_Alarm(XC364119).mp3",
        audio_folder / "AmericanRobin_Song(XC1046358).mp3",
        audio_folder / "AmericanRobin_Call(XC572223).mp3",
        audio_folder / "NorthernMockingbird_Call(XC1176057).mp3",
        audio_folder / "NorthernMockingbird_Mimic(redeyedvirio).mp3",
        audio_folder / "NorthernMockingbird_Song(XC1190882).mp3",

    ]

    I, fs = load_mp3(input_file, target_samprate=0)
    denoised = denoise_audio(I, fs=int(fs), k=25)
    query_env = extract_envelope(denoised, fs=int(fs))

    # trim silence before/after 15% below peak volume
    singing = np.where(query_env > 0.15 * np.max(query_env))[0]
    if len(singing) > 0:
        query_env = query_env[singing[0] : singing[-1] + 1]
    
    query = normalize_signal(query_env)

    # self-correlate for quantitative verification
    qnorm = float(np.linalg.norm(query))
    self_corr = float(np.max(np.abs(correlate(query, query, mode="full", method="fft")))*100)

    print("Verify:")
    print(f"Signal scaled to total energy: {qnorm:.6f} (Expected value = 1.0")
    print(f"Self-correlation: {self_corr:.2f}% (Expected value = 100.0%")
    if not np.isclose(qnorm, 1.0, atol=1e-5):
        raise ValueError(f"Query signal != 1.0; {qnorm:.6f}")
    if not np.isclose(self_corr, 100.0, atol=1e-3):
        raise ValueError(f"Self-correlation != 100.0%; {self_corr:.2f}%")

    scores = compute_similarity_scores(query, int(fs), candidate_files)
    for name, score in scores.items():
        print(f"{name}: {score:.2f} / 100")

    best_match, best_score = max(scores.items(), key=lambda item: item[1])
    print(
        f"\nThis sounds most like: {best_match} with a score of"
        f" {best_score:.2f}/100."
    )

    plot_top_matches(scores, top_n=5)


if __name__ == "__main__":
    main()
