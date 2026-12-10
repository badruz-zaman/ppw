#!/usr/bin/env python3
"""
download_pdf.py — Pengunduh otomatis PDF Open Access dari hasil_slr/hasil_gabungan.csv.

Sumber legal Open Access yang dicek berurutan untuk setiap artikel:
  1. Unpaywall API (berdasarkan DOI)
  2. OpenAlex API (berdasarkan DOI, atau pencarian judul jika DOI kosong)
  3. Semantic Scholar API (openAccessPdf)
  4. Pola PDF langsung untuk penerbit Open Access umum (PLOS, BMC/SpringerOpen, Copernicus/ISPRS)

Output di folder hasil_slr/:
  - PDF_Berhasil_Download/       : Folder berisi seluruh file PDF yang valid & berhasil diunduh
  - rekap_status_download.csv    : Rekap status semua artikel (Berhasil / Gagal)
  - daftar_pdf_gagal.csv         : Khusus list referensi yang file PDF-nya TIDAK dapat didownload

Pemakaian:
  python download_pdf.py --email badruzzamannnnn@gmail.com
  python download_pdf.py --email badruzzamannnnn@gmail.com --start 1 --end 15   # jika dibagi per mahasiswa
"""

import argparse
import csv
import datetime as dt
import re
import time
from pathlib import Path
from urllib.parse import quote_plus

import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

HEADERS_PDF = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "application/pdf,application/octet-stream,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

HEADERS_API = {
    "User-Agent": "slr-pdf-downloader/1.0 (academic-research)",
    "Accept": "application/json",
}


def log(msg: str) -> None:
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


def sanitize_filename(text: str, max_len: int = 55) -> str:
    """Bersihkan teks agar aman menjadi nama file Windows."""
    clean = re.sub(r'[\\/:*?"<>|\r\n\t]+', " ", text or "")
    clean = re.sub(r"[^A-Za-z0-9 _-]+", "", clean)
    clean = re.sub(r"\s+", "_", clean).strip("_-")
    return clean[:max_len] or "untitled"


def build_pdf_filename(idx: int, row: dict) -> str:
    author_raw = (row.get("authors") or "Anon").split(";")[0].split(",")[0].strip()
    author_clean = sanitize_filename(author_raw.split()[0] if author_raw else "Anon", max_len=18)
    year = re.sub(r"[^0-9]", "", row.get("year") or "")[:4] or "0000"
    title_clean = sanitize_filename(row.get("title") or "paper", max_len=48)
    return f"{idx:02d}_{author_clean}_{year}_{title_clean}.pdf"


def norm_doi(doi: str) -> str:
    if not doi:
        return ""
    doi = doi.strip().lower()
    doi = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", doi)
    return doi.strip("/")


def collect_candidate_pdf_urls(session: requests.Session, row: dict, email: str) -> list[tuple[str, str]]:
    """Kumpulkan daftar (sumber, url_pdf) legal Open Access dari beberapa API."""
    doi = norm_doi(row.get("doi", ""))
    title = (row.get("title") or "").strip()
    candidates: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add_url(src: str, url: str) -> None:
        if url and url.startswith(("http://", "https://")) and url not in seen:
            seen.add(url)
            candidates.append((src, url))

    # 1. Unpaywall API (sangat akurat untuk PDF Open Access resmi)
    if doi:
        try:
            r = session.get(
                f"https://api.unpaywall.org/v2/{doi}",
                params={"email": email or "student@trunojoyo.ac.id"},
                headers=HEADERS_API,
                timeout=15,
            )
            if r.status_code == 200:
                data = r.json()
                best = data.get("best_oa_location") or {}
                if best.get("url_for_pdf"):
                    add_url("Unpaywall (Best OA)", best["url_for_pdf"])
                for loc in data.get("oa_locations") or []:
                    if loc.get("url_for_pdf"):
                        add_url("Unpaywall (OA)", loc["url_for_pdf"])
            time.sleep(0.15)
        except Exception:
            pass

    # 2. OpenAlex API (via DOI, atau cari judul jika DOI kosong)
    try:
        oa_data = None
        if doi:
            r = session.get(
                f"https://api.openalex.org/works/doi:{doi}",
                params={"mailto": email} if email else {},
                headers=HEADERS_API,
                timeout=15,
            )
            if r.status_code == 200:
                oa_data = r.json()
        elif title:
            r = session.get(
                "https://api.openalex.org/works",
                params={"search": title, "per-page": 1, **({"mailto": email} if email else {})},
                headers=HEADERS_API,
                timeout=15,
            )
            if r.status_code == 200:
                res = r.json().get("results") or []
                if res:
                    # Pastikan kemiripan judul cukup dekat agar tidak salah artikel
                    found_title = re.sub(r"[^a-z0-9]", "", (res[0].get("title") or "").lower())
                    orig_title = re.sub(r"[^a-z0-9]", "", title.lower())
                    if found_title and (found_title == orig_title or orig_title[:35] in found_title):
                        oa_data = res[0]
        if oa_data:
            best_loc = oa_data.get("best_oa_location") or {}
            if best_loc.get("pdf_url"):
                add_url("OpenAlex (Best OA)", best_loc["pdf_url"])
            oa_info = oa_data.get("open_access") or {}
            if oa_info.get("oa_url") and oa_info["oa_url"].lower().endswith(".pdf"):
                add_url("OpenAlex (OA URL)", oa_info["oa_url"])
            for loc in oa_data.get("locations") or []:
                if loc.get("pdf_url"):
                    add_url("OpenAlex (Location)", loc["pdf_url"])
        time.sleep(0.15)
    except Exception:
        pass

    # 3. Semantic Scholar API
    if doi:
        try:
            r = session.get(
                f"https://api.semanticscholar.org/graph/v1/paper/DOI:{doi}",
                params={"fields": "openAccessPdf"},
                headers=HEADERS_API,
                timeout=15,
            )
            if r.status_code == 200:
                oa_pdf = (r.json().get("openAccessPdf") or {}).get("url")
                if oa_pdf:
                    add_url("Semantic Scholar", oa_pdf)
            time.sleep(0.25)
        except Exception:
            pass

    # 4. Pola URL PDF resmi untuk penerbit 100% Open Access tertentu
    if doi.startswith("10.1371/journal.pone."):
        add_url("PLOS ONE Direct", f"https://journals.plos.org/plosone/article/file?id={doi}&type=printable")
    elif doi.startswith("10.1186/"):
        add_url("BMC/SpringerOpen Direct", f"https://link.springer.com/content/pdf/{doi}.pdf")

    return candidates


def try_download_pdf(session: requests.Session, url: str, dest: Path) -> tuple[bool, str, float]:
    """Coba unduh URL dan validasi bahwa hasilnya benar-benar file PDF asli (%PDF-)."""
    try:
        r = session.get(url, headers=HEADERS_PDF, timeout=30, allow_redirects=True, verify=False)
        if r.status_code != 200:
            return False, f"HTTP {r.status_code}", 0.0

        content = r.content
        if len(content) < 10_000:
            return False, "File terlalu kecil (bukan PDF penuh)", 0.0

        # Validasi magic bytes PDF (%PDF-) agar tidak menyimpan halaman HTML paywall/CAPTCHA
        if not content[:1024].lstrip().startswith(b"%PDF-"):
            return False, "Respons berupa HTML/Paywall/Challenge (bukan file PDF)", 0.0

        dest.write_bytes(content)
        size_kb = round(len(content) / 1024, 1)
        return True, "OK", size_kb
    except requests.Timeout:
        return False, "Timeout koneksi", 0.0
    except Exception as exc:
        return False, f"Error: {type(exc).__name__}", 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description="Download PDF Open Access dari hasil_gabungan.csv.")
    ap.add_argument("--input", default="hasil_slr/hasil_gabungan.csv", help="File CSV hasil crawling")
    ap.add_argument("--out-dir", default="hasil_slr", help="Folder output utama")
    ap.add_argument("--email", default="badruzzamannnnn@gmail.com", help="Email untuk Unpaywall/OpenAlex")
    ap.add_argument("--start", type=int, default=1, help="Nomor urut artikel awal (1-based)")
    ap.add_argument("--end", type=int, default=0, help="Nomor urut artikel akhir (0 = sampai akhir)")
    args = ap.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        raise SystemExit(f"File input tidak ditemukan: {in_path.resolve()}")

    out_dir = Path(args.out_dir)
    pdf_dir = out_dir / "PDF_Berhasil_Download"
    pdf_dir.mkdir(parents=True, exist_ok=True)

    with open(in_path, "r", encoding="utf-8-sig", newline="") as f:
        all_rows = list(csv.DictReader(f))

    total_all = len(all_rows)
    start_idx = max(1, args.start)
    end_idx = total_all if args.end <= 0 else min(total_all, args.end)

    log(f"Membaca {total_all} artikel dari {in_path}")
    log(f"Memproses artikel nomor {start_idx} s.d. {end_idx} -> simpan ke {pdf_dir}")

    session = requests.Session()
    rekap_rows: list[dict] = []
    gagal_rows: list[dict] = []
    ok_count = 0

    for idx in range(start_idx, end_idx + 1):
        row = all_rows[idx - 1]
        doi = norm_doi(row.get("doi", ""))
        title = (row.get("title") or "").strip()
        doi_link = f"https://doi.org/{doi}" if doi else ""
        scholar_link = f"https://scholar.google.com/scholar?q={quote_plus(title)}" if title else ""
        filename = build_pdf_filename(idx, row)
        dest_path = pdf_dir / filename

        # Jika file PDF sudah pernah diunduh sebelumnya dan valid, langsung lewati
        if dest_path.exists() and dest_path.stat().st_size >= 10_000:
            size_kb = round(dest_path.stat().st_size / 1024, 1)
            ok_count += 1
            log(f"[{idx:02d}/{end_idx:02d}] SUDAH ADA : {filename} ({size_kb} KB)")
            rekap_rows.append({
                "No": idx,
                "Status": "Berhasil",
                "Nama_File_PDF": filename,
                "Ukuran_KB": size_kb,
                "Sumber_PDF": "Cache Lokal",
                "Judul": title,
                "Penulis": row.get("authors", ""),
                "Tahun": row.get("year", ""),
                "Jurnal": row.get("journal", ""),
                "DOI": doi,
                "Link_DOI": doi_link,
                "Link_Google_Scholar": scholar_link,
                "Catatan": "PDF sudah tersedia di folder",
            })
            continue

        candidates = collect_candidate_pdf_urls(session, row, args.email)
        downloaded = False
        used_source = ""
        used_size = 0.0
        last_reason = "Closed Access / Paywall (Tidak ditemukan tautan PDF Open Access)"

        if not doi and not candidates:
            last_reason = "Tanpa DOI & tidak ditemukan PDF Open Access"

        for src_name, pdf_url in candidates:
            ok, reason, size_kb = try_download_pdf(session, pdf_url, dest_path)
            if ok:
                downloaded = True
                used_source = src_name
                used_size = size_kb
                break
            last_reason = f"{src_name}: {reason}"

        if downloaded:
            ok_count += 1
            log(f"[{idx:02d}/{end_idx:02d}] BERHASIL  : {filename} ({used_size} KB) [{used_source}]")
            rekap_rows.append({
                "No": idx,
                "Status": "Berhasil",
                "Nama_File_PDF": filename,
                "Ukuran_KB": used_size,
                "Sumber_PDF": used_source,
                "Judul": title,
                "Penulis": row.get("authors", ""),
                "Tahun": row.get("year", ""),
                "Jurnal": row.get("journal", ""),
                "DOI": doi,
                "Link_DOI": doi_link,
                "Link_Google_Scholar": scholar_link,
                "Catatan": "Berhasil diunduh otomatis",
            })
        else:
            log(f"[{idx:02d}/{end_idx:02d}] GAGAL     : {title[:60]}... | {last_reason}")
            rec = {
                "No": idx,
                "Status": "Tidak Dapat Didownload",
                "Nama_File_PDF": "",
                "Ukuran_KB": 0,
                "Sumber_PDF": "",
                "Judul": title,
                "Penulis": row.get("authors", ""),
                "Tahun": row.get("year", ""),
                "Jurnal": row.get("journal", ""),
                "DOI": doi,
                "Link_DOI": doi_link,
                "Link_Google_Scholar": scholar_link,
                "Catatan": last_reason,
            }
            rekap_rows.append(rec)
            gagal_rows.append(rec)

    fields = [
        "No", "Status", "Nama_File_PDF", "Ukuran_KB", "Sumber_PDF",
        "Judul", "Penulis", "Tahun", "Jurnal", "DOI",
        "Link_DOI", "Link_Google_Scholar", "Catatan",
    ]

    rekap_path = out_dir / "rekap_status_download.csv"
    gagal_path = out_dir / "daftar_pdf_gagal.csv"

    with open(rekap_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rekap_rows)

    with open(gagal_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(gagal_rows)

    total_proc = len(rekap_rows)
    log("=" * 60)
    log("SELESAI DOWNLOAD PDF")
    log(f"  Total artikel diproses : {total_proc}")
    log(f"  Berhasil diunduh PDF   : {ok_count} ({ok_count / max(total_proc, 1):.0%})")
    log(f"  Tidak dapat didownload : {len(gagal_rows)}")
    log(f"  Folder PDF             : {pdf_dir.resolve()}")
    log(f"  Rekap lengkap          : {rekap_path.resolve()}")
    log(f"  Daftar PDF gagal       : {gagal_path.resolve()}")


if __name__ == "__main__":
    main()
