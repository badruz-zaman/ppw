# =============================================================================
# kueri.py — Kueri pencarian SLR (dibaca otomatis oleh slr_fetch.py)
# Tulis kueri seperti biasa: tanda kutip ganda di dalam kueri TIDAK perlu di-escape.
# Setiap baris diapit tanda kutip tunggal '...', dan baris-baris itu otomatis tersambung.
# Jangan lupa spasi di akhir baris (sebelum tanda kutip penutup) agar kata tidak menempel.
# =============================================================================

TAHUN_MULAI = 2016
TAHUN_AKHIR = 2026

# --- Scopus (LIMIT-TO tidak berlaku di API; pakai DOCTYPE() dan LANGUAGE()) ---
SCOPUS = (
    'TITLE-ABS-KEY('
    '("Sentinel-2" OR "multispectral imagery" OR "optical satellite data" OR "agricultural fields") '
    'AND ("cloud removal" OR "cloud reconstruction" OR "gap-filling" OR "deep learning" '
    'OR "CNN" OR "GAN" OR "Transformer") '
    'AND ("traditional methods" OR "cloud masking" OR "without cloud removal" OR "statistical methods") '
    'AND ("classification accuracy" OR "Overall Accuracy" OR "OA" OR "F1-Score" '
    'OR "Kappa coefficient" OR "performance improvement") '
    'AND ("agricultural land cover classification" OR "crop type mapping" '
    'OR "precision agriculture" OR "remote sensing")'
    ') AND (DOCTYPE(ar) OR DOCTYPE(cp)) AND LANGUAGE(english)'
)

# --- Web of Science (TS = Topic) ---
WOS = (
    'TS=("Sentinel-2" OR "multispectral imagery" OR "optical satellite data" OR "agricultural fields") '
    'AND TS=("cloud removal" OR "cloud reconstruction" OR "gap-filling" OR "deep learning" '
    'OR CNN OR GAN OR Transformer) '
    'AND TS=("traditional methods" OR "cloud masking" OR "without cloud removal" OR "statistical methods") '
    'AND TS=("classification accuracy" OR "Overall Accuracy" OR OA OR "F1-Score" '
    'OR "Kappa coefficient" OR "performance improvement") '
    'AND TS=("agricultural land cover classification" OR "crop type mapping" '
    'OR "precision agriculture" OR "remote sensing")'
)

# --- ScienceDirect: field "title" (judul) AND "qs" (isi lengkap), masing-masing maks 250 karakter
#     dan maks 8 operator Boolean per field. Kueri dari Kata Kunci baru.txt dipecah menjadi 3 sub-kueri
#     agar seluruh istilah tercakup tanpa melanggar batas karakter/operator API ScienceDirect.
#     Hasil dari ketiga sub-kueri otomatis digabung & dibuang duplikatnya oleh slr_fetch.py.
SCIENCEDIRECT = [
    {
        "title": (
            '"Sentinel-2" OR "multispectral imagery" OR "optical satellite data" '
            'OR "agricultural fields" OR "crop type mapping" OR "precision agriculture"'
        ),
        "qs": (
            '("cloud removal" OR "cloud reconstruction" OR "gap-filling" OR "deep learning") '
            'AND ("traditional methods" OR "cloud masking" OR "without cloud removal") '
            'AND ("classification accuracy" OR "Overall Accuracy")'
        ),
    },
    {
        "title": (
            '"agricultural land cover classification" OR "crop type mapping" '
            'OR "precision agriculture" OR "remote sensing" '
            'OR "cloud removal" OR "cloud reconstruction"'
        ),
        "qs": (
            '("Sentinel-2" OR "multispectral imagery") '
            'AND ("CNN" OR "GAN" OR "Transformer") '
            'AND ("cloud masking" OR "statistical methods") '
            'AND ("F1-Score" OR "Kappa coefficient")'
        ),
    },
    {
        "title": (
            '"Sentinel-2" OR "agricultural land cover classification" '
            'OR "crop type mapping" OR "precision agriculture"'
        ),
        "qs": (
            '("cloud removal" OR "cloud reconstruction" OR "gap-filling") '
            'AND ("traditional methods" OR "without cloud removal" OR "statistical methods") '
            'AND ("Kappa coefficient" OR "performance improvement")'
        ),
    },
]
