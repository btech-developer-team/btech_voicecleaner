"""Pengambil suara orang bicara - versi 18 (tanpa GPU).

Alur: ambil audio -> cari bagian bermusik -> pisahkan suara orang di bagian itu (Demucs)
-> redam ketikan dan noise (RNNoise) -> deteksi ucapan (Silero VAD) -> buang jeda
-> AI mendengarkan ucapan (Whisper), yang disimpan hanya yang jelas bahasa Indonesia -> simpan MP3 atau WAV.
"""
import ctypes
import html
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor

BASE = os.path.dirname(os.path.abspath(__file__))
HASIL = os.path.join(BASE, "hasil")       # tidak pernah dihapus otomatis
TMP = os.path.join(BASE, "sementara")     # dikosongkan setiap aplikasi dibuka
shutil.rmtree(TMP, ignore_errors=True)
os.makedirs(TMP, exist_ok=True)
os.makedirs(HASIL, exist_ok=True)
os.environ["GRADIO_TEMP_DIR"] = TMP
try:
    import certifi
    ca = certifi.where()
    os.environ.setdefault("SSL_CERT_FILE", ca)
    os.environ.setdefault("REQUESTS_CA_BUNDLE", ca)
except Exception:
    pass

import gradio as gr
import imageio_ffmpeg
import numpy as np
from faster_whisper.vad import VadOptions, get_speech_timestamps

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
SR = 44100       # kebutuhan Demucs
SR_VAD = 16000
SR_OUT = 48000   # kebutuhan RNNoise, sekaligus hasil akhir
MODEL_NOISE = os.path.join(BASE, "model", "sh.rnnn")   # untuk peredam noise cadangan
BLOCK = 60       # detik per blok, supaya RAM tidak penuh
CONTEXT = 2      # detik tambahan di tepi blok agar sambungan halus
CORES = os.cpu_count() or 4
WORKERS = max(1, min(5, CORES // 3))   # pekerjaan paralel di CPU
_model = None
VERSI = 18
MUSIC_AUTO, MUSIC_ALWAYS, MUSIC_OFF = "Otomatis", "Selalu bersihkan", "Tidak ada musik"
FILTER_ISLAMI = "Aamiin, salam, sholawat"
FILTER_KASAR = "Kata kasar"
MODE_AMAN, MODE_BERSIH, MODE_SEMUA = "Aman", "Bersih", "Simpan semua ucapan"
MODEL_CEPAT, MODEL_TELITI = "Cepat", "Teliti"

# Ejaan tidak perlu lengkap: huruf dobel dan tanda baca disamakan sebelum dicocokkan.
KATA_ISLAMI = r"""
amin( amin)*( ya (rabal|robal) (alamin|alamiin))? | ya (rabal|robal) alamin
as?alamu ?a?laikum( wa? ?rahmatulahi?)?( ta ?ala)?( wa? ?barakatuh?)?
wa? ?alaiku?m ?u?s?salam( wa? ?rahmatulahi?)?( wa? ?barakatuh?)?
alahuma s(h|y)?[ao]l+[iy]( wa ?salim)?( wa ?barik)?( ala)?( s(a|ay)yidina)?( muham?mad)?( wa ?ala ali( s(a|ay)yidina)?( muham?mad)?)?
s(h|y)?[ao]l+[aou]l+[ao]h[uo] ?[au]?laihi? ?wa? ?sal+am
s(h|y)?[ao]l+[aou]l+[ao]h[uo] ?ala ?muham?mad
(?<=nabi )saw | (?<=muhamad )saw | (?<=rasululah )saw
امين | الهم صل[يى]?( وسلم)?( وبارك)?( على)?( سيدنا)?( محمد)? | صلى اله عليه وسلم | السلام عليكم( ورحمة اله)?( وبركاته)?
"""
KATA_KASAR = r"""
anjing | anjir | anjrit | anjay | asu | bangsat | bajingan | brengsek | keparat | kampret | goblok? | goblog | tolol
k[o]?ntol | memek | (nge)?ntot | ngentot | jancu?o?k | jancuk | dancok | pukimak | setan alas
fuck(ing|er)? | motherfucker | shit | bullshit | bitch | asshole
"""
PANGGILAN = {"pak", "bapak", "bang", "mas", "ustad", "ustadz", "kiai", "kyai", "kh", "haji", "al", "bin", "muhamad"}
# Bacaan Arab yang ditulis AI dengan huruf Latin, sesudah ejaannya disamakan.
LATIN_ARAB = set("""
wa fi min ina ana ila ala an ma la lam lan man qola qala qul qulu yaqulu yaqul kana kanu huwa hiya hum hadza hada hadzihi dzalika
dalika alahu alaha alahi lilahi lilah bilahi bilah walahu walahi rasulalahi rasululahi rasulilahi rasulahu rasuluhu nabiyi nabiyu
alaihi alayhi alaihim alaikum alaika ilaihi ilaika anhu anhum anha lahu lahum laha bihi bihim biha fihi fiha minhu minhum
ladzi aladzi aladzina ladzina aladina ladina amanu ayuha yayuha nas nasu nasi mukminin mukminina muminin muminina muslimin muslimina
hamda hamdu hamdulilah alhamdu nahmaduhu nastainuhu nastaghfiruhu nastagfiruhu naudzu naudzubilah audzu audzubilahi syururi
anfusina sayiati amalina yahdihilah mudhila yudhlil hadiya asyhadu ashadu ilaha ilalah wahdahu syarika abduhu warasuluhu
rabana robana rabi robi rabika rabihim rabal robal atina dunya akhirati waqina adzaban adzaba nari alamin alamina rahmani rahimi
bismi bismilahi rahmanir rahim maliki yaumi yaumidin iyaka nabudu nastain ihdina shirathal shirotol mustaqim mustakim siratal
anamta ghairil maghdubi dhalin walad dholin bimaruf munkar yauma yaumal qiyamati jazakumulah barakalahu lakum lana lahuma
sayidina muhamadin ali alihi washahbihi wasahbihi ashabihi ajmain amabadu bakdu kulu kulukum kulun mina minal anal inal inama
walakin walakina aw au tsuma suma idza iza faida faidza falam falama fala faman waman wama wala walam wain wakana faqala faqola
""".split())
BUKAN_ARAB = {"wali", "walau", "walaupun", "walikota", "bila", "bilang", "bilamana", "film", "filsafat", "lilin", "walhasil", "bilal"}
KELUARGA_ARAB = ("ar", "fa", "ur", "ps", "sd", "he")     # bacaan Arab sering tertukar ke bahasa ini
KELUARGA_INDO = ("id", "ms", "jw", "su", "en", "tl")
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


def run_ffmpeg(args, cwd=None):
    p = subprocess.run([FFMPEG, "-hide_banner", "-nostdin", "-y", *args], capture_output=True, cwd=cwd)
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


def has_cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def load_whisper(size, workers=1):
    use_cuda = has_cuda()
    device = "cuda" if use_cuda else "cpu"
    key = (size, workers, device)
    if key not in _whisper:
        from faster_whisper import WhisperModel
        try:
            _whisper[key] = WhisperModel(
                size,
                device=device,
                compute_type="float16" if use_cuda else "int8",
                num_workers=1 if use_cuda else workers,
                cpu_threads=min(8, CORES) if workers == 1 else 2,
            )
        except Exception as e:
            if use_cuda:
                cpu_key = (size, workers, "cpu")
                if cpu_key not in _whisper:
                    _whisper[cpu_key] = WhisperModel(
                        size, device="cpu", compute_type="int8", num_workers=workers,
                        cpu_threads=min(8, CORES) if workers == 1 else 2)
                return _whisper[cpu_key]
            raise Gagal("model pendengar ucapan gagal diunduh. Pastikan internet aktif, lalu coba lagi. "
                        f"({type(e).__name__}: {e})")
    return _whisper[key]


def score_windows(audio, size, cells, windows, report, step):
    """Nilai tiap sel = rata-rata tebakan dari semua jendela yang memuatnya."""
    model = load_whisper(size, WORKERS)

    def guess(window):
        chance = dict(model.detect_language(audio[int(window[0] * SR_VAD):int(window[1] * SR_VAD)])[2])
        arab = sum(chance.get(x, 0) for x in KELUARGA_ARAB)
        indo = sum(chance.get(x, 0) for x in KELUARGA_INDO)
        # Kalau tebakannya menyebar ke bahasa lain, jangan terlalu percaya.
        return arab / max(arab + indo, 0.3)

    values = [[] for _ in cells]
    with ThreadPoolExecutor(WORKERS) as pool:
        for k, (window, value) in enumerate(zip(windows, pool.map(guess, windows))):
            for c in window[2]:
                values[c].append(value)
            report((k + 1) / len(windows), None, step)
    return [sum(v) / len(v) if v else 0 for v in values]


def make_windows(spans, size):
    """Bagi ucapan menjadi sel sepanjang kira-kira `size` detik, dinilai lewat jendela dua sel."""
    cells, windows = [], []
    for start, end in spans:
        count, first = max(1, int(round((end - start) / size))), len(cells)
        width = (end - start) / count
        cells += [(start + k * width, start + (k + 1) * width) for k in range(count)]
        if count == 1:
            windows.append((start, end, [first]))
        windows += [(start + k * width, start + (k + 2) * width, [first + k, first + k + 1]) for k in range(count - 1)]
    return cells, windows


def language_scores(audio, report):
    """Nilai 0-1 seberapa Arab tiap potongan pendek: [(mulai, selesai, nilai)]."""
    cells, windows = make_windows(find_speech(audio, 0.35, 0.2, 50), 2)
    if not cells:
        return []
    rough = score_windows(audio, "base", cells, windows, report, "mengenali bahasa")
    # Rekaman pendek diperiksa teliti seluruhnya, jadi tidak bergantung pada tebakan tahap 1.
    short = sum(b - a for a, b in cells) <= 600
    # Tahap 2: bagian yang ada tanda Arabnya diperiksa lagi per 1 detik dengan model yang lebih teliti.
    # Bagian yang jelas Indonesia dilewati supaya tetap cepat.
    suspect = [short or any(v >= 0.05 for v in rough[max(0, k - 1):k + 2]) for k in range(len(cells))]
    again = join_spans([(a, b) for (a, b), yes in zip(cells, suspect) if yes], 0.02)
    result = [(a, b, v) for (a, b), v, yes in zip(cells, rough, suspect) if not yes]
    if again:
        fine, windows = make_windows(again, 1)
        values = score_windows(audio, "small", fine, windows, report, "memeriksa bagian Arab")
        result += [(a, b, v) for (a, b), v in zip(fine, values)]
    return sorted(result)


def listen(audio, size, report):
    """Ubah ucapan menjadi kata berwaktu: [(kata rapi, mulai, selesai, tulisan asli, keyakinan)]."""
    report(0, None, "mendengarkan ucapan (pertama kali mengunduh model dulu)")
    model = load_whisper(size)
    parts, _ = model.transcribe(audio, beam_size=1, word_timestamps=True, vad_filter=True,
                                language="id", condition_on_previous_text=False)
    words, total = [], len(audio) / SR_VAD
    for part in parts:
        for w in part.words or []:
            for token in rapikan(w.word).split():
                words.append((token, w.start, w.end, w.word.strip(), w.probability))
        report(min(1, part.end / total), None, "mendengarkan ucapan")
    return tighten(words)


def tighten(words):
    """Kata yang waktunya melar biasanya menutupi bacaan yang tidak ditulis AI. Pendekkan supaya bacaan itu terlihat."""
    out = []
    for k, (token, start, end, shown, sure) in enumerate(words):
        most = max(0.6, 0.11 * len(shown))
        if end - start > most + 0.3:
            joined = k and start - words[k - 1][2] < 0.15      # menyambung dari kata sebelumnya: awalnya yang benar
            start, end = (start, start + most) if joined or not k else (end - most, end)
        out.append((token, start, end, shown, sure))
    return out


def is_script(token):
    return any("\u0600" <= c <= "\u06ff" for c in token)


def is_latin_arabic(token):
    return token in LATIN_ARAB or (len(token) >= 6 and token not in BUKAN_ARAB
                                   and re.match(r"(wal|bil|lil|fil|minal|ilal|alal)[a-z]+(i|u|a|in|un|an)$", token) is not None)


def arabic_from_text(words, cells):
    """Cari deretan kata Arab di hasil pendengaran, baik huruf Arab maupun Latin."""
    def score(a, b):
        near = [v for x, y, v in cells if y > a and x < b]
        return max(near) if near else 0

    found, i = [], 0
    while i < len(words):                       # huruf Arab
        j = i
        while j < len(words) and is_script(words[j][0]):
            j += 1
        # AI kadang menulis ucapan Indonesia dengan huruf Arab, jadi minta sedikit dukungan nilai bahasa.
        if j - i >= 2 and score(words[i][1], words[j - 1][2]) >= 0.12:
            found.append((words[i][1], words[j - 1][2]))
        i = max(j, i + 1)
    marks = [is_latin_arabic(w[0]) for w in words]
    i = 0
    while i < len(words):                       # huruf Latin: mulai dari kata Arab, boleh diselingi 2 kata lain
        if not marks[i]:
            i += 1
            continue
        last, hits, j = i, 1, i + 1
        while j < len(words) and j - last <= 3 and words[j][1] - words[j - 1][2] < 2:
            if marks[j]:
                last, hits = j, hits + 1
            j += 1
        if hits >= 4 and hits / (last - i + 1) >= 0.5:
            found.append((words[i][1], words[last][2]))
        i = last + 1
    return found


def join_spans(spans, space):
    out = []
    for a, b in sorted(spans):
        if out and a - out[-1][1] <= space:
            out[-1][1] = max(b, out[-1][1])
        else:
            out.append([a, b])
    return out


def find_words(words, islami, kasar):
    """Cari kata yang tidak diinginkan di hasil pendengaran."""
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


def quiet_point(audio, at, reach=0.25):
    """Geser titik potong ke saat paling sepi di sekitarnya, supaya tidak memotong tengah kata."""
    hop = SR_VAD // 50
    first = max(0, int((at - reach) * SR_VAD))
    part = audio[first:int((at + reach) * SR_VAD)]
    count = len(part) // hop
    if count < 3:
        return at
    power = (part[:count * hop].reshape(count, hop) ** 2).mean(1)
    return (first + (int(np.argmin(np.convolve(power, np.ones(3), "same")[1:-1])) + 1.5) * hop) / SR_VAD


def subtract(spans, holes):
    out = []
    for start, end in spans:
        for a, b in holes:
            if b <= start or a >= end:
                continue
            if a > start:
                out.append((start, a))
            start = max(start, b)
        if end > start:
            out.append((start, end))
    return out


def keep_indonesian(words, cells, speech, filters, mode):
    """Pilih bagian yang jelas bahasa Indonesia. Yang tidak dikenali tidak ikut disimpan."""
    clean = mode == MODE_BERSIH
    least, limit, hidden = (0.5, 0.3, 0.3) if clean else (0.3, 0.55, 0.55)
    banned = [(a, b) for a, b, *_ in find_words(words, FILTER_ISLAMI in filters, FILTER_KASAR in filters)]
    banned += arabic_from_text(words, cells)

    def score(a, b):
        near = [(min(b, y) - max(a, x), v) for x, y, v in cells if y > a and x < b]
        return max(near)[1] if near else 0

    status = []                                 # 2 jelas Indonesia, 1 ragu, 0 buang
    for token, a, b, _, sure in words:
        middle, arab = (a + b) / 2, score(a, b)
        if is_script(token) or any(x <= middle <= y for x, y in banned) or arab >= limit + (0.2 if sure >= 0.8 else 0):
            status.append(0)
        elif sure >= least and not (is_latin_arabic(token) and arab >= 0.15):
            status.append(2)
        else:
            status.append(1 if arab < limit * 0.6 else 0)
    # Satu atau dua kata ragu yang diapit kata jelas tetap disimpan supaya kalimatnya utuh.
    k = 0
    while k < len(words):
        n = k
        while n < len(words) and status[n] == 1:
            n += 1
        if n > k:
            inside = k > 0 and n < len(words) and status[k - 1] == 2 and status[n] == 2
            fine = inside and n - k <= (1 if clean else 3) and words[n - 1][2] - words[k][1] <= (0.8 if clean else 1.6)
            status[k:n] = [2 if fine else 0] * (n - k)
        k = max(n, k + 1)
    spans = []
    for (_, a, b, _, _), yes in zip(words, status):
        if not yes:
            continue
        if spans:
            before = spans[-1][1]
            lost = sum(y - x for x, y in overlap([(before, a)], speech)) if a > before else 0
            dropped = any(not ok and before - 0.01 <= (w[1] + w[2]) / 2 <= a + 0.01 for w, ok in zip(words, status))
            if lost < hidden and not dropped:
                spans[-1][1], spans[-1][2] = max(before, b), spans[-1][2] + 1
                continue
        spans.append([a, b, 1])
    # Satu kata yang berdiri sendiri di tengah bagian yang dibuang biasanya salah dengar.
    return [(a, b) for a, b, n in spans if n >= 2 or (not clean and b - a >= 0.5)]


def make_rows(job, filters, mode):
    """Bagi seluruh rekaman jadi baris simpan dan buang yang saling menyambung."""
    total, words, speech = job["total"], job["words"], job["speech"]
    if mode == MODE_SEMUA:
        return []
    sound = np.array(np.memmap(job["clean"], dtype=np.int16, mode="r")[::3], np.float32) / 32768
    keep = keep_indonesian(words, job["cells"], speech, filters, mode)
    edges = []
    for a, b in keep:
        a, b = quiet_point(sound, max(0, a - 0.05), 0.08), quiet_point(sound, min(total, b + 0.07), 0.08)
        if edges and a - edges[-1][1] < 0.05:
            edges[-1][1] = b
        else:
            edges.append([max(0, a), min(total, b)])
    rows, at = [], 0.0

    def add(a, b, drop):
        text = " ".join(w[3] for w in words if a <= (w[1] + w[2]) / 2 < b)
        rows.append({"start": a, "end": b, "from": a, "text": text or "(tidak dikenali)",
                     "why": "Bukan Indonesia" if drop else "", "drop": drop})

    for a, b in edges:
        if a > at:
            silent = sum(y - x for x, y in overlap([(at, a)], speech)) < 0.1
            if silent and rows:
                rows[-1]["end"] = a
            elif not silent:
                add(at, a, True)
            else:
                a = at
        add(a, b, False)
        at = b
    if total > at:
        if rows and sum(y - x for x, y in overlap([(at, total)], speech)) < 0.1:
            rows[-1]["end"] = total
        else:
            add(at, total, True)
    return rows


def detection_log(job, mode):
    """Catatan untuk mencari tahu kenapa sesuatu lolos atau ikut terbuang."""
    lines = [f"File: {job['name']} | versi {VERSI} | {mode}", "", "KEPUTUSAN"]
    lines += [f"{x['start']:7.1f} - {x['end']:7.1f}  {'BUANG ' if x['drop'] else 'simpan'}  {x['text']}" for x in job["rows"]]
    lines += ["", "NILAI ARAB PER POTONGAN, KATA YANG DIDENGAR, DAN KEYAKINANNYA"]
    for a, b, v in job["cells"]:
        heard = " ".join(f"{w[3]}({100 * w[4]:.0f})" for w in job["words"] if a <= (w[1] + w[2]) / 2 < b)
        lines.append(f"{a:7.1f} - {b:7.1f}  {100 * v:3.0f}%  {heard}")
    return "\n".join(lines) + "\n"


def parse_manual(text):
    """Baca "0:03.6-0:06.7, 22-24" menjadi daftar bagian yang dibuang, dalam detik."""
    number = r"(\d+(?::\d+){0,2}(?:[.,]\d(?!\d))?)"
    pattern = re.compile(number + r"\s*(?:-|\u2013|sampai|s/d)\s*" + number)

    def seconds(value):
        total = 0.0
        for part in value.replace(",", ".").split(":"):
            total = total * 60 + float(part)
        return total

    text = text or ""
    if re.sub(r"[\s,;]+", "", pattern.sub("", text)):
        raise gr.Error("Format buang manual belum pas. Contoh: 0:03.6-0:06.7, 0:22-0:24")
    cuts = [(seconds(a), seconds(b), "Manual", "") for a, b in pattern.findall(text)]
    if any(b <= a for a, b, *_ in cuts):
        raise gr.Error("Di buang manual, waktu selesai harus lebih besar dari waktu mulai.")
    return cuts


def apply_cuts(segments, cuts):
    """Keluarkan bagian yang dibuang dari daftar yang disimpan."""
    for a, b, *_ in cuts:
        left = []
        for start, end in segments:
            if b <= start or a >= end:
                left.append((start, end))
                continue
            left += [(x, y) for x, y in ((start, a), (b, end)) if y - x >= 0.2]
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


def split_vocal(model, wav):
    """Jalankan Demucs di GPU (CUDA) kalau tersedia, atau semua inti CPU."""
    import torch
    from demucs.apply import apply_model
    if torch.cuda.is_available():
        with torch.inference_mode():
            return apply_model(model, wav, shifts=0, split=True, overlap=0.1, device="cuda").cpu()
    before = torch.get_num_threads()
    # Beberapa potongan sekaligus lebih cepat daripada satu potongan dengan banyak thread.
    workers = min(3, WORKERS)
    try:
        if workers > 1:
            torch.set_num_threads(max(1, before // workers))
        with torch.inference_mode():
            return apply_model(model, wav, shifts=0, split=True, overlap=0.1, device="cpu",
                               num_workers=workers if workers > 1 else 0)
    finally:
        torch.set_num_threads(before)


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
        report(0, None, "menyiapkan pemisah musik (pertama kali mengunduh dulu)")
        model = load_model()
        vocal = model.sources.index("vocals")
        ramp = np.linspace(0, 1, SR // 20, dtype=np.float32)   # 50 ms
        done, t0 = 0, time.time()
        for i, j, opens, closes in blocks:
            a, b = max(0, i - CONTEXT * SR), min(len(mix), j + CONTEXT * SR)
            wav = torch.from_numpy(mix[a:b].T.astype(np.float32) / 32768)
            mean, std = wav.mean(), wav.std() + 1e-8
            est = split_vocal(model, ((wav - mean) / std)[None])[0, vocal].cpu()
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
    """Pustaka RNNoise, atau None kalau tidak tersedia untuk komputer ini (misalnya Mac Intel)."""
    # Pustakanya dibuka langsung supaya paket pendukung yang tidak dipakai tidak ikut dimuat.
    spec = importlib.util.find_spec("pyrnnoise")
    if spec is None:
        return None
    folder = os.path.dirname(spec.origin)
    name = {"win32": "rnnoise.dll", "darwin": "librnnoise.dylib"}.get(sys.platform, "librnnoise.so")
    path = os.path.join(folder, name)
    try:
        lib = ctypes.CDLL(path)
    except OSError:
        return None
    ptr = ctypes.POINTER(ctypes.c_float)
    lib.rnnoise_create.argtypes, lib.rnnoise_create.restype = [ctypes.c_void_p], ctypes.c_void_p
    lib.rnnoise_destroy.argtypes, lib.rnnoise_destroy.restype = [ctypes.c_void_p], None
    lib.rnnoise_process_frame.argtypes = [ctypes.c_void_p, ptr, ptr]
    lib.rnnoise_process_frame.restype = ctypes.c_float
    lib.rnnoise_get_frame_size.restype = ctypes.c_int
    return lib


def denoise_ffmpeg(path):
    """Peredam cadangan: filter arnndn (juga berbasis RNNoise) dari FFmpeg bawaan."""
    size, out = os.path.getsize(path), path + ".redam"
    raw = ["-f", "s16le", "-ar", str(SR_OUT), "-ac", "1"]
    # Nama model tanpa folder, karena titik dua dan spasi di path mengacaukan penulisan filter.
    run_ffmpeg([*raw, "-i", path, "-af", "arnndn=m=" + os.path.basename(MODEL_NOISE), *raw, out],
               cwd=os.path.dirname(MODEL_NOISE))
    os.truncate(out, size)    # panjang harus sama persis; kekurangan diisi hening
    os.replace(out, path)


def denoise(path):
    """Redam ketikan, klik, dan noise ruangan, langsung di file mono 48 kHz."""
    lib = load_rnnoise()
    if lib is None:
        return denoise_ffmpeg(path)
    data = np.memmap(path, dtype=np.int16, mode="r+")
    size = lib.rnnoise_get_frame_size()
    step, warm = size * 100 * 30, size * 100 * 10    # potongan 30 detik, pemanasan 10 detik

    def clean(first):
        # Pemanasan membuat RNNoise sudah kenal noise-nya, jadi sambungan antarpotongan halus.
        begin, stop = max(0, first - warm), min(first + step, len(data))
        source = np.array(data[begin:stop])
        out = np.empty(stop - first, np.int16)
        buf = np.zeros(size, dtype=np.float32)
        ptr = buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        state = lib.rnnoise_create(None)
        try:
            for i in range(0, len(source), size):
                frame = source[i:i + size]
                buf[:] = 0
                buf[:len(frame)] = frame
                lib.rnnoise_process_frame(state, ptr, ptr)
                at = begin + i - first
                if at >= 0:
                    out[at:at + len(frame)] = np.clip(buf[:len(frame)], -32768, 32767)
        finally:
            lib.rnnoise_destroy(state)
        return out

    workers = max(1, min(8, CORES // 2))
    starts = list(range(0, len(data), step))
    with ThreadPoolExecutor(workers) as pool:
        # Per kelompok: hasil baru ditulis setelah kelompok berikutnya tidak lagi butuh data aslinya.
        waiting = []
        for k in range(0, len(starts), workers):
            group = starts[k:k + workers]
            done = list(zip(group, pool.map(clean, group)))
            for first, out in waiting:
                data[first:first + len(out)] = out
            waiting = done
        for first, out in waiting:
            data[first:first + len(out)] = out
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


def process_one(path, music_mode, remove_noise, sensitivity, gap, mode, size, report):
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
               "rows": [], "words": [], "cells": [], "speech": []}
        if mode != MODE_SEMUA:
            job["cells"] = language_scores(audio, report)
            job["words"] = listen(audio, size, report)
            job["speech"] = find_speech(audio, 0.35, 0.2, 0)
        return job
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def is_yes(value):
    return value in (True, "true", "True")


def make_table(jobs):
    table, number = [], 0
    for job in jobs:
        for row in job["rows"]:
            number += 1
            row["no"] = number
            begin = row["from"]
            table.append([not row["drop"], number, clock(int(begin))[0 if begin >= 3600 else 3:] + f".{int(begin * 10) % 10}",
                          row["text"], row["why"]])
    return table


def read_ticks(table):
    """Baris yang tidak dicentang berarti dibuang: {nomor: dibuang}."""
    return {int(float(row[1])): not is_yes(row[0]) for row in table if str(row[1]).strip()}


def remember(jobs, table):
    """Samakan centang di layar dengan data. Kalau ada yang berubah, keadaan sebelumnya disimpan untuk undo."""
    ticks = read_ticks(table)
    rows = [row for job in jobs for row in job["rows"]]
    if any(ticks.get(row["no"], row["drop"]) != row["drop"] for row in rows):
        push_undo(jobs)
        for row in rows:
            row["drop"] = ticks.get(row["no"], row["drop"])


def push_undo(jobs):
    for job in jobs:
        job["undo"] = (job.get("undo") or [])[-49:] + [[dict(row) for row in job["rows"]]]


def undo_button(jobs):
    steps = len(jobs[0].get("undo") or []) if jobs else 0
    return gr.update(interactive=steps > 0, value=f"Undo ({steps})" if steps else "Undo")


def tick_changed(jobs, table):
    if jobs:
        remember(jobs, table)
    return jobs, undo_button(jobs)


def undo(jobs, table):
    """Kembali satu langkah: centang atau pecah baris terakhir."""
    if jobs:
        remember(jobs, table)       # centang yang baru saja diklik juga dihitung satu langkah
    if not jobs or not jobs[0].get("undo"):
        raise gr.Error("Belum ada yang bisa dibatalkan.")
    for job in jobs:
        job["rows"] = job["undo"].pop()
    return jobs, make_table(jobs), None, "Satu langkah dibatalkan. Klik **Terapkan centang** untuk memperbarui audionya.", \
        undo_button(jobs)


def split_row(jobs, table, number):
    """Pecah satu baris jadi potongan sekitar 1 detik, dipotong di saat paling sepi."""
    if jobs:
        remember(jobs, table)
    for job in jobs or []:
        for k, row in enumerate(job["rows"]):
            if row["no"] != number:
                continue
            data = np.memmap(job["clean"], dtype=np.int16, mode="r")
            first, last = row["start"], row["end"]
            for start, end in job["segments"]:          # abaikan jeda di tepi baris
                if start <= row["from"] < end:
                    first, last = max(first, start), min(last, end)
            count = max(2, int(round((last - first) / 1.0)))
            if last - first < 0.5:
                raise gr.Error("Baris ini sudah terlalu pendek untuk dipecah.")
            sound = np.array(data[int(row["start"] * SR_OUT):int(row["end"] * SR_OUT)][::3], np.float32) / 32768
            width = (last - first) / count
            edges = [row["start"]]
            for n in range(1, count):
                at = quiet_point(sound, first + n * width - row["start"], 0.3 * width) + row["start"]
                edges.append(min(max(at, edges[-1] + 0.15), row["end"] - 0.15 * (count - n)))
            edges.append(row["end"])
            parts = []
            for a, b in zip(edges, edges[1:]):
                text = " ".join(w[3] for w in job["words"] if a <= (w[1] + w[2]) / 2 < b)
                parts.append({"start": a, "end": b, "from": max(a, first), "text": text or "(suara tanpa tulisan)",
                              "why": "Pecahan", "drop": False})
            for part in parts:
                part["drop"] = row["drop"]
            push_undo(jobs)
            job["rows"][k:k + 1] = parts
            return jobs, make_table(jobs), None, f"Baris {number} dipecah jadi {count} (baris {number} sampai {number + count - 1}).", undo_button(jobs)
    raise gr.Error("Klik dulu tulisan di baris yang mau dipecah.")


# Porsi tiap tahap di bilah kemajuan, supaya angkanya terus naik.
STAGES = (("membaca", 0, 0.02), ("mencari bagian", 0.02, 0.04), ("menyiapkan", 0.04, 0.05), ("meredam", 0.5, 0.55),
          ("mengenali", 0.55, 0.68), ("memeriksa", 0.68, 0.8), ("mendengarkan", 0.8, 1))


try:
    import spaces
    gpu_task = spaces.GPU(duration=300)
except Exception:
    def gpu_task(fn):
        return fn


@gpu_task
def process(path, mode, filters, quality, music_mode, remove_noise, sensitivity, gap, manual_text, fmt,
            old_jobs, progress=gr.Progress()):
    if not path:
        raise gr.Error("Pilih filenya dulu.")
    parse_manual(manual_text)       # salah ketik ketahuan sebelum proses yang lama
    for job in old_jobs or []:
        shutil.rmtree(job["dir"], ignore_errors=True)

    def report(frac, left, step=None):
        low, high = next((x[1:] for x in STAGES if step and step.startswith(x[0])), (0.05, 0.5))
        text = (step or "memisahkan musik").capitalize()
        if left is not None:
            text += f", sisa tahap ini sekitar {short_time(left)}"
        progress(low + (high - low) * frac, desc=text)

    size = "large-v3-turbo" if quality == MODEL_TELITI else "small"
    try:
        jobs = [process_one(path, music_mode, remove_noise, sensitivity, gap, mode, size, report)]
    except Gagal as e:
        raise gr.Error(f"Gagal: {e}.")
    show = gr.update(visible=True)
    return jobs, *decide(jobs, mode, filters, manual_text, fmt), show, gr.update(visible=mode != MODE_SEMUA), \
        gr.update(visible=mode == MODE_SEMUA), gr.Tabs(selected="pengaturan" if mode == MODE_SEMUA else "perbaiki")


def decide(jobs, mode, filters, manual_text, fmt):
    """Tentukan yang disimpan lalu buat audionya. Tidak perlu mendengarkan ulang."""
    for job in jobs:
        job["rows"], job["undo"] = make_rows(job, filters, mode), []
    table = make_table(jobs)
    logs = []
    for job in jobs:
        if job["rows"]:
            logs.append(detection_log(job, mode))
            with open(job["base"] + "_catatan.txt", "w", encoding="utf-8-sig") as f:
                f.write(logs[-1])
    return *export(jobs, table, manual_text, fmt), table, "\n\n".join(logs), undo_button(jobs)


def change_mode(jobs, mode, filters, manual_text, fmt):
    """Ganti pilihan sesudah diproses: hasil langsung dibuat ulang tanpa mendengarkan lagi."""
    if not jobs:
        return [gr.skip()] * 6
    if mode != MODE_SEMUA and not all(job["words"] for job in jobs):
        gr.Info("Klik Ambil suara lagi untuk memakai pilihan ini.")
        return [gr.skip()] * 6
    return decide(jobs, mode, filters, manual_text, fmt)


def new_source(path, old_jobs):
    for job in old_jobs or []:
        shutil.rmtree(job["dir"], ignore_errors=True)
    return None, gr.update(interactive=bool(path)), gr.update(visible=False), [], \
        gr.update(visible=False), gr.update(visible=True), None, "Klik tulisan di salah satu baris untuk mendengarkan.", \
        gr.Tabs(selected="pengaturan")


def open_folder():
    try:
        if sys.platform == "win32":
            os.startfile(HASIL)
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", HASIL])
    except OSError:
        gr.Info(f"Folder hasil ada di {HASIL}")


def short_time(sec):
    sec = int(round(sec))
    if sec < 60:
        return f"{sec} dtk"
    if sec < 3600:
        return f"{sec // 60} mnt" + (f" {sec % 60} dtk" if sec % 60 else "")
    return f"{sec // 3600} jam {sec % 3600 // 60} mnt"


def result_card(items, skipped):
    cards = "".join(
        f'<div class="hasil"><div class="nama">{html.escape(name)}</div><div class="angka">'
        f'<div><b>{short_time(total)}</b><span>Asli</span></div>'
        f'<div class="utama"><b>{short_time(kept)}</b><span>Hasil</span></div>'
        f'<div class="buang"><b>{short_time(max(0, total - kept))}</b><span>Dibuang</span></div></div></div>'
        for name, total, kept in items)
    return cards + "".join(f'<div class="lewat">{html.escape(name)}: dilewati, semua bagiannya dibuang.</div>' for name in skipped)


def export(jobs, table, manual_text, fmt):
    if not jobs:
        raise gr.Error("Klik Ambil suara dulu.")
    manual = parse_manual(manual_text)
    ticks = read_ticks(table)
    outputs, items, skipped = [], [], []
    for job in jobs:
        dropped = [(row["start"], row["end"]) for row in job["rows"] if ticks.get(row["no"], row["drop"])]
        cuts = join_spans(dropped + [(a, b) for a, b, *_ in manual], 0.01)
        kept = apply_cuts(job["segments"], cuts)
        if not kept:
            skipped.append(job["name"])
            continue
        try:
            outputs.append(build(job, kept, fmt))
        except Gagal as e:
            raise gr.Error(str(e))
        items.append((job["name"], job["total"], sum(b - a for a, b in kept)))
    if not outputs:
        raise gr.Error("Tidak ada ucapan Indonesia yang cukup jelas. Coba pilihan Aman, atau Ketelitian: Teliti.")
    return outputs[0], outputs[0], result_card(items, skipped)


def play_row(jobs, event: gr.SelectData):
    """Putar suara asli baris yang diklik."""
    try:
        number = int(float(event.row_value[1]))
    except (TypeError, ValueError, IndexError, AttributeError):
        return gr.skip(), gr.skip(), gr.skip()
    for job in jobs or []:
        for row in job["rows"]:
            if row["no"] == number:
                data = np.memmap(job["clean"], dtype=np.int16, mode="r")
                part = np.array(data[int(row["start"] * SR_OUT):int(row["end"] * SR_OUT)])
                return (SR_OUT, part), number, f"**Baris {number}** dipilih."
    return gr.skip(), gr.skip(), gr.skip()


CSS = """
.gradio-container {width: 100% !important; max-width: 1560px !important; overflow-x: clip !important; margin: 0 auto !important; padding: 14px 24px 16px !important;}
html, body {overflow-x: clip;}
.gradio-container main {width: 100% !important; padding: 0 !important;}
button.secondary {border: 1px solid var(--button-secondary-border-color) !important;}
.rata, .rata .html-container, .rata > div {padding: 0 !important;}
.kepala {display: flex; flex-wrap: wrap; align-items: baseline; gap: 2px 16px;}
.kepala h1 {font-size: 24px; line-height: 1.2; margin: 0; font-weight: 700; color: var(--body-text-color);}
.kepala p, .kaki {color: var(--body-text-color-subdued); margin: 0;}
.kepala p {font-size: 15px;}
.kaki {font-size: 14px; text-align: center;}
.langkah {font-size: 16px; font-weight: 600; margin: 4px 0 -4px; color: var(--body-text-color);}
.unggah button .wrap {font-size: 0 !important; min-height: 0;}
.unggah button .wrap .or {display: none;}
.unggah button .wrap::after {content: "Tarik file ke sini, atau klik untuk memilih"; font-size: 16px; line-height: 1.5;
                             color: var(--body-text-color); text-align: center;}
.pilihan .wrap {display: grid !important; grid-template-columns: 1fr; gap: 6px;}
.pilihan label {width: 100%; padding: 10px 14px !important; font-size: 15px;}
.tombol-utama {min-height: 50px; font-size: 17px !important;}
.rata .hasil {border: 1px solid var(--border-color-primary); border-radius: 8px; padding: 10px 16px !important;
        background: var(--block-background-fill);}
.hasil .nama {font-size: 14px; color: var(--body-text-color-subdued); margin-bottom: 4px; overflow-wrap: anywhere;}
.hasil .angka {display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px;}
.hasil .angka b {display: block; font-size: clamp(16px, 4.6vw, 22px); font-variant-numeric: tabular-nums;
                 color: var(--body-text-color);}
.hasil .angka span {font-size: 13px; color: var(--body-text-color-subdued);}
.hasil .utama b {color: var(--primary-700);}
.dark .hasil .utama b {color: var(--primary-300);}
.rata .kosong {border: 1px dashed var(--border-color-primary); border-radius: 8px; padding: 40px 24px !important;
         text-align: center; font-size: 15px; line-height: 1.6; color: var(--body-text-color-subdued);}
.kolom {gap: 28px !important;}
.kolom > .column, .kolom .samping .column {gap: 10px !important;}
.gradio-container main > .column, .gradio-container main > div > .column {gap: 10px !important;}
.samping .tabitem {padding: 10px 0 0 !important;}
.samping {gap: 0 !important;}
.samping .tab-wrapper {margin-bottom: 0 !important;}
.samping .form {gap: 0;}
.samping .form .block {padding: 9px 12px !important;}
.samping .form .wrap label {padding-top: 6px; padding-bottom: 6px;}
.samping textarea {border: 1px solid var(--border-color-primary) !important;}
.samping button[role="tab"] {font-size: 16px; font-weight: 600;}
.samping button[role="tab"].selected {color: var(--primary-700) !important;}
.dark .samping button[role="tab"].selected {color: var(--primary-300) !important;}
.cuplikan {min-height: 192px;}
.lewat {font-size: 14px; color: var(--body-text-color-subdued); padding: 4px 2px;}
footer {display: none !important;}
"""
THEME = gr.themes.Soft(primary_hue="teal", neutral_hue="slate", font=["Segoe UI", "system-ui", "sans-serif"]).set(
    body_text_color_subdued="*neutral_600", body_text_color_subdued_dark="*neutral_300",
    block_border_width="1px", block_border_color="*neutral_300", block_border_color_dark="*neutral_600",
    button_primary_background_fill="*primary_700", button_primary_background_fill_hover="*primary_800",
    button_primary_background_fill_dark="*primary_700", button_primary_background_fill_hover_dark="*primary_600",
    button_secondary_border_color="*neutral_300", button_secondary_border_color_dark="*neutral_500",
    checkbox_border_color="*neutral_500", checkbox_border_color_dark="*neutral_400", checkbox_border_width="1px",
    checkbox_label_border_width="1px", checkbox_label_border_color="*neutral_300",
    checkbox_label_border_color_dark="*neutral_600", checkbox_label_border_color_selected="*primary_700",
    checkbox_label_border_color_selected_dark="*primary_400",
    checkbox_label_background_fill_selected="*primary_50", checkbox_label_background_fill_selected_dark="*primary_900",
    checkbox_label_text_color_selected="*neutral_900", checkbox_label_text_color_selected_dark="white",
    checkbox_background_color_selected="*primary_700", checkbox_border_color_selected="*primary_700",
    block_label_text_color="*neutral_700", block_label_background_fill="transparent",
    block_title_text_color="*neutral_800", block_title_text_color_dark="*neutral_100",
    block_label_text_color_dark="*neutral_200", block_label_background_fill_dark="transparent")
LOOK = {"theme": THEME, "css": CSS}
# Daftar ditahan di posisinya selama barisnya diperbarui, sampai pengguna menggulir sendiri.
HOLD = """(...args) => {
  const areas = () => [...document.querySelectorAll('.daftar *')].filter(
    e => /(auto|scroll)/.test(getComputedStyle(e).overflowY) && e.scrollHeight > e.clientHeight + 2);
  const hold = {page: window.scrollY, list: Math.max(0, ...areas().map(e => e.scrollTop)), until: performance.now() + 15000};
  window.tahanDaftar = hold;
  const stop = () => { hold.until = 0; };
  ['wheel', 'touchmove', 'keydown', 'mousedown'].forEach(n => window.addEventListener(n, stop, {once: true, passive: true}));
  const keep = () => {
    if (performance.now() > hold.until || window.tahanDaftar !== hold) return;
    areas().forEach(e => { if (Math.abs(e.scrollTop - hold.list) > 1) e.scrollTop = hold.list; });
    if (Math.abs(window.scrollY - hold.page) > 1) window.scrollTo(0, hold.page);
    requestAnimationFrame(keep);
  };
  requestAnimationFrame(keep);
  return args;
}"""
RELEASE = "() => { if (window.tahanDaftar) window.tahanDaftar.until = Math.min(window.tahanDaftar.until, performance.now() + 700); }"
# Gradio 6 menerima tema di launch(), Gradio 5 di Blocks().
NEW_GRADIO = int(gr.__version__.split(".")[0]) >= 6

ON_SPACE = bool(os.environ.get("SPACE_ID"))
with gr.Blocks(title="BTECH - Voice Cleaner", **({} if NEW_GRADIO else LOOK)) as demo:
    jobs = gr.State()
    chosen = gr.State()
    gr.HTML('<div class="kepala"><h1>BTECH - Voice Cleaner</h1>'
            '<p>Masukkan video, ambil ucapannya saja. Tanpa musik, noise, jeda, dan bacaan Arab.</p></div>',
            elem_classes="rata")
    with gr.Row(equal_height=False, elem_classes="kolom"):
        with gr.Column(min_width=340):
            gr.HTML('<div class="langkah">1. Pilih satu video atau audio</div>', elem_classes="rata")
            source = gr.File(show_label=False, file_types=["video", "audio"], type="filepath", file_count="single",
                             height=245, elem_classes="unggah")
            gr.HTML('<div class="langkah">2. Apa yang mau disimpan?</div>', elem_classes="rata")
            mode = gr.Radio([("Bersih: hanya ucapan Indonesia yang jelas (disarankan)", MODE_BERSIH),
                             ("Aman: ucapan Indonesia lebih terjaga, Arab bisa tersisa sedikit", MODE_AMAN),
                             ("Semua ucapan: cuma buang musik, noise, dan jeda", MODE_SEMUA)],
                            value=MODE_BERSIH, show_label=False, container=False, elem_classes="pilihan")
            go = gr.Button("Ambil suara", variant="primary", size="lg", interactive=False, elem_classes="tombol-utama")
            status = gr.HTML(visible=False)
            with gr.Column(visible=False) as result:
                gr.HTML('<div class="langkah">3. Hasilnya</div>', elem_classes="rata")
                info = gr.HTML(elem_classes="rata")
                preview = gr.Audio(label="Dengarkan hasilnya", type="filepath", interactive=False)
                with gr.Row():
                    download = gr.DownloadButton("Unduh hasil", variant="primary")
                    folder = gr.Button("Buka folder hasil", visible=not ON_SPACE)
                gr.HTML('<div class="kaki">Kurang pas? Ganti pilihan di langkah 2, hasilnya langsung dibuat ulang.</div>',
                        elem_classes="rata")
        with gr.Column(min_width=340):
            with gr.Tabs(elem_classes="samping", selected="pengaturan") as tabs:
                with gr.Tab("Pengaturan", id="pengaturan"):
                    with gr.Row():
                        quality = gr.Radio([MODEL_CEPAT, MODEL_TELITI], value=MODEL_CEPAT, label="Ketelitian",
                                           info="Teliti lebih akurat, tapi lama (unduh 1,6 GB).", min_width=220)
                        fmt = gr.Radio(["MP3", "WAV"], value="MP3", label="Format hasil",
                                       info="MP3 kecil, WAV untuk diedit lagi.", min_width=220)
                    music_mode = gr.Radio([MUSIC_AUTO, MUSIC_ALWAYS, MUSIC_OFF], value=MUSIC_AUTO, label="Musik latar",
                                          info="Kalau musik masih tersisa, pilih Selalu bersihkan.")
                    with gr.Row():
                        sensitivity = gr.Slider(0.2, 0.8, 0.5, step=0.05, label="Kepekaan", min_width=220,
                                                info="Naikkan kalau ucapan pelan terbuang.")
                        gap = gr.Slider(0.3, 3.0, 0.8, step=0.1, label="Batas jeda (detik)", min_width=220,
                                        info="Jeda lebih panjang dibuang.")
                    with gr.Row():
                        filters = gr.CheckboxGroup([FILTER_ISLAMI, FILTER_KASAR], value=[FILTER_ISLAMI, FILTER_KASAR],
                                                   label="Buang juga", scale=3, min_width=300)
                        remove_noise = gr.Checkbox(True, label="Redam noise", info="Ketikan, klik, kipas", scale=1, min_width=140)
                    manual_text = gr.Textbox(show_label=False, container=False,
                                             placeholder="Buang manual, waktu di video asli. Contoh: 0:03.6-0:06.7, 0:22-0:24")
                with gr.Tab("Perbaiki per bagian", id="perbaiki"):
                    empty = gr.HTML('<div class="kosong">Daftar ucapan muncul di sini sesudah file diproses. '
                                    'Yang dicentang ikut ke hasil, yang tidak dicentang dibuang.</div>',
                                    elem_classes="rata")
                    with gr.Column(visible=False) as fixer:
                        with gr.Row():
                            split = gr.Button("Pecah baris ini", min_width=120)
                            back = gr.Button("Undo", interactive=False, min_width=90)
                            make = gr.Button("Terapkan centang", variant="primary", min_width=150)
                        picked = gr.Markdown("Klik tulisan di salah satu baris untuk mendengarkan.")
                        table = gr.Dataframe(headers=["Ikut", "No", "Waktu", "Ucapan", "Tanda"],
                                             datatype=["bool", "number", "str", "str", "str"], type="array", elem_classes="daftar",
                                             interactive=True, wrap=True, max_height=400,
                                             column_widths=["14%", "8%", "15%", "44%", "19%"],
                                             label="Yang dicentang ikut ke hasil. Klik tulisannya untuk mendengarkan")
                        snippet = gr.Audio(label="Suara baris yang diklik", interactive=False, autoplay=True,
                                           elem_classes="cuplikan")
                        with gr.Accordion("Catatan AI", open=False):
                            log_box = gr.Textbox(show_label=False, lines=6, max_lines=14, interactive=False)
    gr.HTML(f'<div class="kaki">Versi {VERSI}. Semua diproses di laptop ini.</div>', elem_classes="rata")

    shown = [preview, download, info, table, log_box, back]
    source.change(new_source, [source, jobs], [jobs, go, result, table, fixer, empty, snippet, picked, tabs],
                  show_progress="hidden")
    go.click(lambda: (gr.update(value="Sedang diproses...", interactive=False), gr.update(visible=False),
                      gr.update(value='<div style="min-height:64px"></div>', visible=True)), None, [go, result, status], show_progress="hidden").then(
        process, [source, mode, filters, quality, music_mode, remove_noise, sensitivity, gap, manual_text, fmt, jobs],
        [jobs, *shown, result, fixer, empty, tabs], show_progress_on=status).then(
        lambda path: (gr.update(value="Ambil suara", interactive=bool(path)), gr.update(visible=False)), source, [go, status],
        show_progress="hidden")
    mode.input(change_mode, [jobs, mode, filters, manual_text, fmt], shown, show_progress_on=info)
    make.click(export, [jobs, table, manual_text, fmt], [preview, download, info])
    folder.click(open_folder)
    table.select(play_row, jobs, [snippet, chosen, picked], show_progress="hidden")
    # Satu antrean untuk semua perubahan daftar, supaya urutan undo selalu benar.
    edit = {"concurrency_id": "daftar", "concurrency_limit": 1, "show_progress": "hidden"}
    table.input(tick_changed, [jobs, table], [jobs, back], **edit)
    split.click(split_row, [jobs, table, chosen], [jobs, table, chosen, picked, back], js=HOLD, **edit).then(
        None, None, None, js=RELEASE)
    back.click(undo, [jobs, table], [jobs, table, chosen, picked, back], js=HOLD, **edit).then(
        None, None, None, js=RELEASE)

if __name__ == "__main__":
    if ON_SPACE:
        demo.queue(default_concurrency_limit=1, max_size=10)
    demo.launch(
        inbrowser=not ON_SPACE,
        server_name="0.0.0.0" if ON_SPACE else None,
        server_port=int(os.environ.get("PORT", 7860)) if ON_SPACE else None,
        max_file_size="500mb",
        allowed_paths=[HASIL],
        **(LOOK if NEW_GRADIO else {}),
    )