"""Pengambil suara orang bicara - versi 6 (tanpa GPU).

Alur: ambil audio -> cari bagian bermusik -> pisahkan suara orang di bagian itu (Demucs)
-> redam ketikan dan noise (RNNoise) -> deteksi ucapan (Silero VAD) -> buang jeda
-> (opsional) AI mendengar isi ucapan dan membuang yang tidak diinginkan (Whisper) -> simpan MP3 atau WAV.
"""
import ctypes
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata

BASE = os.path.dirname(os.path.abspath(__file__))
HASIL = os.path.join(BASE, "hasil")       # tidak pernah dihapus otomatis
TMP = os.path.join(BASE, "sementara")     # dikosongkan setiap aplikasi dibuka
shutil.rmtree(TMP, ignore_errors=True)
os.makedirs(TMP, exist_ok=True)
os.makedirs(HASIL, exist_ok=True)
os.environ["GRADIO_TEMP_DIR"] = TMP

import gradio as gr
import imageio_ffmpeg
import numpy as np
from faster_whisper.vad import VadOptions, get_speech_timestamps

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
SR = 44100       # kebutuhan Demucs
SR_VAD = 16000
SR_OUT = 48000   # kebutuhan RNNoise, sekaligus hasil akhir
BLOCK = 60       # detik per blok, supaya RAM tidak penuh
CONTEXT = 2      # detik tambahan di tepi blok agar sambungan halus
_model = None
MUSIC_AUTO, MUSIC_ALWAYS, MUSIC_OFF = "Otomatis", "Selalu bersihkan", "Tidak ada musik"
FILTER_ARAB = "Bahasa Arab (ayat, hadis, doa)"
FILTER_ISLAMI = "Aamiin, salam, sholawat"
FILTER_KASAR = "Kata kasar"

# Ejaan tidak perlu lengkap: huruf dobel dan tanda baca disamakan sebelum dicocokkan.
KATA_ISLAMI = r"""
amin( amin)*( ya (rabal|robal) (alamin|alamiin))? | ya (rabal|robal) alamin
as?alamu ?a?laikum( wa? ?rahmatulahi?)?( ta ?ala)?( wa? ?barakatuh?)?
wa? ?alaiku?m ?u?s?salam( wa? ?rahmatulahi?)?( wa? ?barakatuh?)?
alahuma s(h|y)?[ao]l+[iy]( wa ?salim)?( wa ?barik)?( ala)?( s(a|ay)yidina)?( muham?mad)?( wa ?ala ali( s(a|ay)yidina)?( muham?mad)?)?
s(h|y)?[ao]l+[aou]l+[ao]h[uo] ?[au]?laihi? ?wa? ?sal+am
s(h|y)?[ao]l+[aou]l+[ao]h[uo] ?ala ?muham?mad
امين | الهم صل[يى]?( وسلم)?( وبارك)?( على)?( سيدنا)?( محمد)? | صلى اله عليه وسلم | السلام عليكم( ورحمة اله)?( وبركاته)?
"""
KATA_KASAR = r"""
anjing | anjir | anjrit | anjay | asu | bangsat | bajingan | brengsek | keparat | kampret | goblok? | goblog | tolol
k[o]?ntol | memek | (nge)?ntot | ngentot | jancu?o?k | jancuk | dancok | pukimak | setan alas
fuck(ing|er)? | motherfucker | shit | bullshit | bitch | asshole
"""
PANGGILAN = {"pak", "bapak", "bang", "mas", "ustad", "ustadz", "kiai", "kyai", "kh", "haji", "al", "bin", "muhamad"}
_whisper = {}


def rapikan(text):
    """Samakan ejaan: huruf kecil, tanpa harakat, tanda baca, dan huruf dobel."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c) and c not in "\u0640'\u2019\u02bc`-")
    text = re.sub(r"[^\w]+|_", " ", text).strip()
    return re.sub(r"([^\W\d])\1+", r"\1", text)


def susun_pola(daftar):
    bagian = [b.strip() for baris in daftar.strip().splitlines() for b in baris.split(" | ")]
    return re.compile(r"(?<!\w)(?:" + "|".join(sorted(bagian, key=len, reverse=True)) + r")(?!\w)")


class Gagal(Exception):
    pass


def run_ffmpeg(args):
    p = subprocess.run([FFMPEG, "-hide_banner", "-nostdin", "-y", *args], capture_output=True)
    if p.returncode != 0:
        text = p.stderr.decode("utf-8", "replace")
        if "matches no streams" in text:
            raise Gagal("file ini tidak punya suara")
        raise Gagal("FFmpeg gagal: " + " | ".join(text.strip().splitlines()[-3:]))


def clock(sec):
    sec = int(round(sec))
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def load_model():
    global _model
    if _model is None:
        from demucs.pretrained import get_model
        try:
            _model = get_model("htdemucs")
        except Exception as e:
            raise Gagal("model pemisah suara gagal diunduh. Pastikan internet aktif, lalu coba lagi. "
                        f"({type(e).__name__}: {e})")
    return _model


def load_whisper(size):
    if size not in _whisper:
        from faster_whisper import WhisperModel
        try:
            _whisper[size] = WhisperModel(size, device="cpu", compute_type="int8",
                                          cpu_threads=min(8, os.cpu_count() or 4))
        except Exception as e:
            raise Gagal("model pendengar ucapan gagal diunduh. Pastikan internet aktif, lalu coba lagi. "
                        f"({type(e).__name__}: {e})")
    return _whisper[size]


def find_arabic(audio, report):
    """Tebak bahasa tiap potongan 2-8 detik, lalu kembalikan bagian yang berbahasa Arab."""
    pieces = []
    for start, end in find_speech(audio, 0.35, 0.25, 50):
        while end - start > 8:
            pieces.append([start, start + 6])
            start += 6
        if pieces and start - pieces[-1][1] < 0.5 and (end - start < 1.5 or pieces[-1][1] - pieces[-1][0] < 1.5) \
                and end - pieces[-1][0] <= 8:
            pieces[-1][1] = end
        else:
            pieces.append([start, end])
    model, found = load_whisper("base"), []
    for k, (start, end) in enumerate(pieces):
        _, _, probs = model.detect_language(audio[int(start * SR_VAD):int(end * SR_VAD)])
        chance = dict(probs)
        arab = chance.get("ar", 0)
        others = sum(chance.get(x, 0) for x in ("id", "ms", "jw", "su", "en"))
        share = arab / (arab + others + 1e-9)
        # Potongan pendek sering salah tebak, jadi syaratnya lebih ketat.
        if arab > 0.2 and share > (0.6 if end - start >= 2 else 0.85):
            if found and start - found[-1][1] < 0.6:
                found[-1][1] = end
            else:
                found.append([start, end])
        report((k + 1) / len(pieces), None, "mencari bahasa Arab")
    return [(a, b, "Bahasa Arab", "") for a, b in found]


def find_words(audio, islami, kasar, report):
    """Ubah ucapan menjadi teks berwaktu, lalu cari kata yang tidak diinginkan."""
    model = load_whisper("small")
    report(0, None, "mendengarkan ucapan")
    parts, _ = model.transcribe(audio, beam_size=1, word_timestamps=True, vad_filter=True,
                                multilingual=True, condition_on_previous_text=False)
    words, total = [], len(audio) / SR_VAD
    for part in parts:
        for w in part.words or []:
            for token in rapikan(w.word).split():
                words.append((token, w.start, w.end, w.word.strip()))
        report(min(1, part.end / total), None, "mendengarkan ucapan")
    text, starts = "", []
    for token, *_ in words:
        starts.append(len(text))
        text += token + " "
    found = []
    for on, pattern, label in ((islami, KATA_ISLAMI, "Aamiin/salam/sholawat"), (kasar, KATA_KASAR, "Kata kasar")):
        if not on:
            continue
        for m in susun_pola(pattern).finditer(text):
            hit = [i for i, p in enumerate(starts) if m.start() <= p < m.end()]
            if not hit:
                continue
            if words[hit[0]][0] == "amin" and hit[0] and words[hit[0] - 1][0] in PANGGILAN:
                continue        # nama orang, misalnya "Pak Amin"
            shown = " ".join(dict.fromkeys(words[i][3] for i in hit))
            found.append((max(0, words[hit[0]][1] - 0.05), words[hit[-1]][2] + 0.08, label, shown))
    return found


def find_unwanted(audio, filters, report):
    found = find_arabic(audio, report) if FILTER_ARAB in filters else []
    if FILTER_ISLAMI in filters or FILTER_KASAR in filters:
        words = find_words(audio, FILTER_ISLAMI in filters, FILTER_KASAR in filters, report)
        found += [w for w in words if not any(a <= w[0] and w[1] <= b for a, b, *_ in found)]
    return sorted(found)


def apply_cuts(segments, cuts):
    """Keluarkan bagian yang dibuang dari daftar yang disimpan."""
    for a, b, *_ in cuts:
        left = []
        for start, end in segments:
            if b <= start or a >= end:
                left.append((start, end))
                continue
            left += [(x, y) for x, y in ((start, a), (b, end)) if y - x >= 0.15]
        segments = left
    return segments


def find_speech(audio, threshold, gap, pad_ms):
    options = VadOptions(threshold=threshold, min_speech_duration_ms=250,
                         min_silence_duration_ms=int(gap * 1000), speech_pad_ms=pad_ms)
    return [(s["start"] / SR_VAD, s["end"] / SR_VAD)
            for s in get_speech_timestamps(audio, options, sampling_rate=SR_VAD)]


def find_music(audio):
    """Cari bagian yang punya suara latar. Kalau ragu, bagian itu ikut ditandai."""
    hop = SR_VAD // 20                      # 50 ms
    count = len(audio) // hop
    window = np.hanning(hop * 2).astype(np.float32)
    padded = np.concatenate([audio[:count * hop], np.zeros(hop, np.float32)])
    bands = np.empty((count, 80), np.float32)
    tonal = np.empty(count, np.float32)     # tinggi kalau energinya berkumpul di beberapa nada
    for i in range(0, count, 6000):
        idx = np.arange(i, min(i + 6000, count))[:, None] * hop + np.arange(hop * 2)
        power = np.abs(np.fft.rfft(padded[idx] * window, axis=1))[:, :800] ** 2
        bands[i:i + 6000] = power.reshape(len(power), 80, 10).sum(2)
        part = power[:, 8:400]              # 80 Hz sampai 4 kHz
        tonal[i:i + 6000] = np.sort(part, axis=1)[:, -12:].sum(1) / (part.sum(1) + 1e-9)
    # Dengung yang tetap (kipas, AC) dikurangi dulu supaya tidak dikira musik.
    steady = np.percentile(bands, 5, axis=0)
    level = 10 * np.log10(np.maximum(bands - 6 * steady, 0).sum(1) + 1e-9)

    talking = np.zeros(count, bool)
    after = np.zeros(count, bool)           # gema sesudah ucapan jangan dihitung
    for start, end in find_speech(audio, 0.25, 0.1, 0):
        i, j = int(start * 20), int(np.ceil(end * 20))
        talking[i:j] = True
        after[j:j + 6] = True
    if not talking.any():
        return []
    level -= np.percentile(level[talking], 90)

    marks = np.zeros(count, bool)
    # Tanda 1: ada bunyi bernada yang panjang saat tidak ada orang bicara (musik, lonceng).
    loud = (level > -38) & (tonal > 0.7) & ~talking & ~after
    edges = np.flatnonzero(np.diff(np.concatenate([[0], loud.astype(np.int8), [0]])))
    for i, j in zip(edges[::2], edges[1::2]):
        if j - i >= 7:
            marks[i:j] = True
    # Tanda 2: selama 6 detik tidak pernah benar-benar sepi (musik di bawah ucapan).
    for i in range(0, count, 60):
        part = level[i:i + 120]
        if len(part) >= 40 and np.percentile(part, 8) > -36:
            marks[i:i + 120] = True

    regions = []
    for i in np.flatnonzero(marks):
        start, end = max(0, i / 20 - 4), i / 20 + 4
        if regions and start <= regions[-1][1] + 6:
            regions[-1][1] = end
        else:
            regions.append([start, end])
    # Musik hampir sepanjang file: bersihkan semuanya supaya hasilnya seragam.
    if sum(end - start for start, end in regions) > 0.6 * count / 20:
        return [[0, count / 20 + 1]]
    return regions


def overlap(first, second):
    out = [(max(a, c), min(b, d)) for a, b in first for c, d in second]
    return sorted((a, b) for a, b in out if b - a > 0.05)


def separate(full, clean, speech, music, report):
    """Tulis hasil mono ke `clean`: bagian bermusik dipisahkan, sisanya suara asli."""
    mix = np.memmap(full, dtype=np.int16, mode="r").reshape(-1, 2)
    out = np.memmap(clean, dtype=np.int16, mode="w+", shape=(len(mix),))
    for start, end in speech:
        for i in range(int(start * SR), min(int(end * SR), len(mix)), BLOCK * SR):
            j = min(i + BLOCK * SR, int(end * SR), len(mix))
            out[i:j] = mix[i:j].mean(1)
    blocks = []
    for start, end in overlap(speech, music):
        first, stop = int(start * SR), min(int(end * SR), len(mix))
        for i in range(first, stop, BLOCK * SR):
            j = min(i + BLOCK * SR, stop)
            blocks.append((i, j, i == first, j == stop))
    total = sum(j - i for i, j, _, _ in blocks)
    if total:
        import torch
        from demucs.apply import apply_model
        report(0, None, "menyiapkan pemisah musik (pertama kali mengunduh dulu)")
        model = load_model()
        vocal = model.sources.index("vocals")
        ramp = np.linspace(0, 1, SR // 20, dtype=np.float32)   # 50 ms
        done, t0 = 0, time.time()
        for i, j, opens, closes in blocks:
            a, b = max(0, i - CONTEXT * SR), min(len(mix), j + CONTEXT * SR)
            wav = torch.from_numpy(mix[a:b].T.astype(np.float32) / 32768)
            mean, std = wav.mean(), wav.std() + 1e-8
            with torch.inference_mode():
                est = apply_model(model, ((wav - mean) / std)[None], shifts=0, split=True,
                                  overlap=0.1, device="cpu")[0, vocal]
            voice = np.clip((est * std + mean).mean(0).numpy()[i - a:j - a], -1, 1) * 32767
            n = min(len(ramp), (j - i) // 2)
            if opens and n:    # peralihan halus dari suara asli
                voice[:n] = voice[:n] * ramp[:n] + out[i:i + n] * (1 - ramp[:n])
            if closes and n:
                voice[-n:] = voice[-n:] * ramp[:n][::-1] + out[j - n:j] * (1 - ramp[:n][::-1])
            out[i:j] = voice
            done += j - i
            report(done / total, (time.time() - t0) / done * (total - done))
    out.flush()
    del out, mix
    return total / SR


def load_rnnoise():
    # Pustakanya dibuka langsung supaya paket pendukung yang tidak dipakai tidak ikut dimuat.
    folder = os.path.dirname(importlib.util.find_spec("pyrnnoise").origin)
    name = {"win32": "rnnoise.dll", "darwin": "librnnoise.dylib"}.get(sys.platform, "librnnoise.so")
    lib = ctypes.CDLL(os.path.join(folder, name))
    ptr = ctypes.POINTER(ctypes.c_float)
    lib.rnnoise_create.argtypes, lib.rnnoise_create.restype = [ctypes.c_void_p], ctypes.c_void_p
    lib.rnnoise_destroy.argtypes, lib.rnnoise_destroy.restype = [ctypes.c_void_p], None
    lib.rnnoise_process_frame.argtypes = [ctypes.c_void_p, ptr, ptr]
    lib.rnnoise_process_frame.restype = ctypes.c_float
    lib.rnnoise_get_frame_size.restype = ctypes.c_int
    return lib


def denoise(path):
    """Redam ketikan, klik, dan noise ruangan, langsung di file mono 48 kHz."""
    data = np.memmap(path, dtype=np.int16, mode="r+")
    lib = load_rnnoise()
    size, state = lib.rnnoise_get_frame_size(), lib.rnnoise_create(None)
    buf = np.zeros(size, dtype=np.float32)
    ptr = buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    try:
        for i in range(0, len(data), size):
            frame = data[i:i + size]
            buf[:] = 0
            buf[:len(frame)] = frame
            lib.rnnoise_process_frame(state, ptr, ptr)
            data[i:i + size] = np.clip(buf[:len(frame)], -32768, 32767)
    finally:
        lib.rnnoise_destroy(state)
    data.flush()
    del data


def mute_pauses(path, audio):
    """Heningkan sela antarkata, tempat ketikan paling terdengar. Ritme bicara tidak berubah."""
    data = np.memmap(path, dtype=np.int16, mode="r+")
    fade = np.linspace(1, 0, SR_OUT // 50, dtype=np.float32)  # 20 ms
    speech = find_speech(audio, 0.35, 0.2, 100)
    edges = [0.0] + [t for seg in speech for t in seg] + [len(data) / SR_OUT]
    for start, end in zip(edges[::2], edges[1::2]):
        i, j = int(start * SR_OUT), min(int(end * SR_OUT), len(data))
        n = len(fade)
        if j - i <= 2 * n:
            continue
        data[i:i + n] = data[i:i + n] * fade
        data[i + n:j - n] = 0
        data[j - n:j] = data[j - n:j] * fade[::-1]
    data.flush()
    del data


def drop_residue(audio, segments):
    """Buang sisa backsound yang jauh lebih pelan (40 dB) daripada ucapan utama."""
    if len(segments) < 2:
        return segments
    level = [np.sqrt(np.mean(audio[int(a * SR_VAD):int(b * SR_VAD)] ** 2) + 1e-12) for a, b in segments]
    limit = np.percentile(level, 90) / 100
    return [s for s, v in zip(segments, level) if v >= limit]


def build(job, segments, fmt):
    data = np.memmap(job["clean"], dtype=np.int16, mode="r")
    fade = np.linspace(0, 1, SR_OUT // 100, dtype=np.float32)  # 10 ms, cegah bunyi "klik"
    cut = os.path.join(job["dir"], "cut.raw")
    with open(cut, "wb") as f:
        for start, end in segments:
            part = data[int(start * SR_OUT):int(end * SR_OUT)].astype(np.float32)
            n = min(len(fade), len(part) // 2)
            if n:
                part[:n] *= fade[:n]
                part[-n:] *= fade[:n][::-1]
            f.write(part.astype(np.int16).tobytes())
    del data
    output = f"{job['base']}.{fmt.lower()}"
    codec = ["-c:a", "libmp3lame", "-b:a", "160k"] if fmt == "MP3" else ["-c:a", "pcm_s16le"]
    run_ffmpeg(["-f", "s16le", "-ar", str(SR_OUT), "-ac", "1", "-i", cut, *codec, output])
    os.remove(cut)
    return output


def new_base(name):
    """Nama hasil yang belum dipakai, supaya file lama tidak tertimpa."""
    n = 1
    while True:
        base = os.path.join(HASIL, f"{name}_suara" + (f"_{n}" if n > 1 else ""))
        if not any(os.path.exists(base + e) for e in (".mp3", ".wav")):
            return base
        n += 1


def process_one(path, music_mode, remove_noise, sensitivity, gap, fmt, filters, report):
    folder = tempfile.mkdtemp(dir=TMP)
    try:
        name = re.sub(r'[<>:"/\\|?*]', "_", os.path.splitext(os.path.basename(path))[0])
        full, small, clean, voice = (os.path.join(folder, f)
                                     for f in ("full.raw", "small.raw", "clean.raw", "voice.raw"))
        to_vad = ["-ac", "1", "-ar", str(SR_VAD), "-f", "f32le", small]
        to_voice = ["-ac", "1", "-ar", str(SR_OUT), "-f", "s16le", voice]
        cleaned = 0
        report(0, None, "membaca audio")
        if music_mode != MUSIC_OFF:
            run_ffmpeg(["-vn", "-i", path,
                        "-map", "0:a:0", "-ac", "2", "-ar", str(SR), "-f", "s16le", full,
                        "-map", "0:a:0", *to_vad])
            audio = np.fromfile(small, dtype=np.float32)
            # Pemisahan itu berat, jadi lewati bagian yang jelas tidak ada suara orang.
            rough = find_speech(audio, 0.1, 3.0, 1000)
            if not rough:
                raise Gagal("tidak ada ucapan yang terdeteksi")
            everything = [(0, len(audio) / SR_VAD)]
            report(0, None, "mencari bagian bermusik")
            music = everything if music_mode == MUSIC_ALWAYS else find_music(audio)
            cleaned = separate(full, clean, rough, music, report)
            os.remove(full)
            run_ffmpeg(["-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", clean, *to_voice])
            os.remove(clean)
        else:
            run_ffmpeg(["-vn", "-i", path, "-map", "0:a:0", *to_voice])
        if remove_noise:
            report(1, None, "meredam noise")
            denoise(voice)
        run_ffmpeg(["-f", "s16le", "-ar", str(SR_OUT), "-ac", "1", "-i", voice, *to_vad])
        audio = np.fromfile(small, dtype=np.float32)
        total = len(audio) / SR_VAD
        os.remove(small)
        if remove_noise:
            mute_pauses(voice, audio)
        segments = find_speech(audio, 1.0 - sensitivity, gap, 250)
        if cleaned:
            segments = drop_residue(audio, segments)
        if not segments:
            raise Gagal("tidak ada ucapan yang terdeteksi, coba naikkan kepekaan")
        job = {"dir": folder, "clean": voice, "name": name, "base": new_base(name),
               "segments": segments, "total": total, "cleaned": cleaned,
               "cuts": find_unwanted(audio, filters, report) if filters else []}
        kept = apply_cuts(segments, job["cuts"])
        if not kept:
            raise Gagal("semua ucapan masuk daftar yang dibuang, coba kurangi pilihannya")
        return job, build(job, kept, fmt)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def process(paths, music_mode, remove_noise, sensitivity, gap, fmt, filters, old_jobs, progress=gr.Progress()):
    if not paths:
        raise gr.Error("Pilih filenya dulu.")
    for job in old_jobs or []:
        shutil.rmtree(job["dir"], ignore_errors=True)
    jobs, outputs, rows, cut_rows, notes = [], [], [], [], []
    for k, path in enumerate(paths):
        def report(frac, left, step=None, k=k):
            text = f"File {k + 1} dari {len(paths)}"
            if step:
                text += f": {step}"
            if left is not None:
                text += f", sisa file ini sekitar {clock(left)}"
            progress((k + frac) / len(paths), desc=text)
        t0 = time.time()
        try:
            job, output = process_one(path, music_mode, remove_noise, sensitivity, gap, fmt, filters, report)
        except Gagal as e:
            notes.append(f"- **{os.path.basename(path)}**: gagal, {e}.")
            continue
        jobs.append(job)
        outputs.append(output)
        kept = sum(b - a for a, b in apply_cuts(job["segments"], job["cuts"]))
        cut_rows += [[True, job["name"], clock(a), clock(b), why, what] for a, b, why, what in job["cuts"]]
        rows += [[True, job["name"], clock(a), clock(b), round(b - a, 1)] for a, b in job["segments"]]
        notes.append(f"- **{job['name']}**: {clock(job['total'])} menjadi {clock(kept)}, "
                     f"diproses {clock(time.time() - t0)}."
                     + (f" Musik dibersihkan di {clock(job['cleaned'])} audio." if job["cleaned"] else
                        " Tidak ada musik yang terdeteksi." if music_mode == MUSIC_AUTO else "")
                     + (f" AI membuang {len(job['cuts'])} bagian." if filters else ""))
    if not jobs:
        raise gr.Error(" ".join(notes).replace("**", ""))
    info = "\n".join(notes) + f"\n\nTersimpan di folder: `{HASIL}`"
    return jobs, rows, cut_rows, outputs[0], outputs, info, gr.update(interactive=True)


def rebuild(jobs, rows, cut_rows, fmt):
    if not jobs:
        raise gr.Error("Proses filenya dulu.")
    yes = (True, "true", "True")
    outputs, notes, i, c = [], [], 0, 0
    for job in jobs:
        part = rows[i:i + len(job["segments"])]
        i += len(job["segments"])
        chosen = [s for s, r in zip(job["segments"], part) if r[0] in yes]
        cut_part = cut_rows[c:c + len(job["cuts"])]
        c += len(job["cuts"])
        chosen = apply_cuts(chosen, [x for x, r in zip(job["cuts"], cut_part) if r[0] in yes])
        if not chosen:
            notes.append(f"- **{job['name']}**: dilewati, tidak ada yang dicentang.")
            continue
        try:
            outputs.append(build(job, chosen, fmt))
        except Gagal as e:
            raise gr.Error(str(e))
        notes.append(f"- **{job['name']}**: dibuat ulang, {clock(sum(b - a for a, b in chosen))}.")
    if not outputs:
        raise gr.Error("Centang minimal satu bagian.")
    return outputs[0], outputs, "\n".join(notes)


with gr.Blocks(title="Ambil Suara Orang Bicara") as demo:
    gr.Markdown("# Ambil Suara Orang Bicara\nUpload video atau audio. Hasilnya suara orang bicara saja, tanpa backsound dan jeda.")
    jobs = gr.State()
    with gr.Row():
        with gr.Column():
            source = gr.File(label="Video atau audio (boleh beberapa)", file_types=["video", "audio"],
                             type="filepath", file_count="multiple")
            music_mode = gr.Radio([MUSIC_AUTO, MUSIC_ALWAYS, MUSIC_OFF], value=MUSIC_AUTO, label="Musik latar",
                                  info="Otomatis: hanya bagian bermusik yang diproses berat. "
                                       "Kalau musik masih tersisa, pilih Selalu bersihkan.")
            remove_noise = gr.Checkbox(True, label="Redam ketikan, klik, dan noise",
                                       info="Matikan kalau suara orangnya jadi terdengar aneh.")
            sensitivity = gr.Slider(0.2, 0.8, 0.5, step=0.05, label="Kepekaan",
                                    info="Naikkan kalau ada ucapan pelan yang ikut terbuang.")
            gap = gr.Slider(0.3, 3.0, 0.8, step=0.1, label="Buang jeda lebih dari (detik)")
            filters = gr.CheckboxGroup([FILTER_ARAB, FILTER_ISLAMI, FILTER_KASAR], label="Buang juga (pakai AI)",
                                       info="AI mendengarkan isi ucapan, jadi prosesnya lebih lama. "
                                            "Kosongkan kalau semua ucapan mau disimpan.")
            fmt = gr.Radio(["MP3", "WAV"], value="MP3", label="Format hasil")
            go = gr.Button("Ambil suara", variant="primary")
        with gr.Column():
            info = gr.Markdown()
            preview = gr.Audio(label="Dengarkan (file pertama)", type="filepath", interactive=False)
            files = gr.File(label="Unduh hasil", file_count="multiple", interactive=False)
            table = gr.Dataframe(headers=["Simpan", "File", "Mulai", "Selesai", "Detik"],
                                 datatype=["bool", "str", "str", "str", "number"], type="array",
                                 interactive=True, label="Ada yang salah? Hapus centangnya, lalu buat ulang")
            cut_table = gr.Dataframe(headers=["Buang", "File", "Mulai", "Selesai", "Alasan", "Terdengar"],
                                     datatype=["bool", "str", "str", "str", "str", "str"], type="array",
                                     interactive=True, label="Yang dibuang AI. Hapus centang untuk mengembalikan")
            again = gr.Button("Buat ulang", interactive=False)
    go.click(process, [source, music_mode, remove_noise, sensitivity, gap, fmt, filters, jobs],
             [jobs, table, cut_table, preview, files, info, again])
    again.click(rebuild, [jobs, table, cut_table, fmt], [preview, files, info])

if __name__ == "__main__":
    demo.launch(inbrowser=True)
