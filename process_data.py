import pandas as pd
import json
import os
import logging
import re

# ══════════════════════════════════════════════════════════════════════════════
#  1. KONFIGURASI LOGGING & NILAI CONFIG USER_RESPON
# ══════════════════════════════════════════════════════════════════════════════
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

user_respon = {
    "provinsi":                     "Jawa Timur",  

    "hub_kepala": {
        1: "Kepala keluarga", 2: "Istri/suami", 3: "Anak", 4: "Menantu", 
        5: "Cucu", 6: "Orangtua/mertua", 7: "Pembantu/sopir"
    },
    "hub_kepala_default":           "Lainnya",

    "status_perkawinan": {
        1: "Belum kawin", 2: "Kawin", 3: "Cerai hidup", 4: "Cerai mati"
    },
    "status_perkawinan_default":    "Tidak diketahui",

    "id_kondisi_gizi": {
        1: "Kurang Gizi(Wasting)", 2: "Kerdil(Stunting)", 3: "Tidak ada catatan", 8: "Tidak diketahui"
    },
    "id_kondisi_gizi_default":      "Tidak diketahui",

    "id_penyakit_menahun": {
        1: "Tidak ada", 2: "Hipertensi (darah tinggi)", 3: "Rematik", 4: "Asma", 
        5: "Masalah jantung", 6: "Diabetes (kencing manis)", 7: "Tuberkulosis (TBC)", 
        8: "Stroke", 9: "Kanker atau tumor ganas", 10: "Gagal ginjal", 11: "Heamophilia", 
        12: "HIV/AIDS", 13: "Kolesterol tinggi", 14: "Sirosis hati", 15: "Thalasemia", 
        16: "Leukimia", 17: "Alzheimer"
    },
    "id_penyakit_menahun_default":  "Tidak diketahui",

    "hambatan": {
        1: "Ya, sama sekali tidak bisa",
        2: "Ya, banyak kesulitan dan membutuhkan bantuan",
        3: "Ya, sedikit kesulitan, tapi tidak membutuhkan bantuan"
    },
    "hambatan_default":             "Tidak mengalami kesulitan",

    "id_status_keberadaan_keluarga": {
        1: "Ditemukan / Aktif", 2: "Pindah", 3: "Meninggal Dunia", 4: "Tidak Ditemukan"
    },
    "id_status_keberadaan_keluarga_default": "Tidak Diketahui",
}

def decode(mapping: dict, default: str, val) -> str:
    try: key = int(val)
    except (ValueError, TypeError): return default
    return mapping.get(key, default)

def decode_pbi(val) -> str:
    """Mengonversi nilai integer kolom PBI (1/0) dari CSV menjadi string kualitatif"""
    try:
        key = int(val)
        if key == 1: return "Ya"
        elif key == 0: return "Tidak"
    except (ValueError, TypeError): pass
    return "Tidak diketahui"

def build_ringkasan_profil_narasi(rd) -> str:
    return (
        f"Warga berusia {rd['umur']} tahun dengan posisi hubungan keluarga sebagai {rd['hub_kepala']} "
        f"dan status pernikahan {rd['status_perkawinan']}. Secara ekonomi, status kesejahteraan berada "
        f"pada desil nasional {rd['desil_nasional']} dengan status keberadaan lapangan: {rd['status_keberadaan']}. "
        f"Kondisi kesehatan mencatat riwayat gizi {rd['kondisi_gizi']}, status kepesertaan PBI Jaminan Kesehatan: {rd['pbi']}, "
        f"serta indikasi penyakit menahun: {rd['penyakit_menahun']}. Evaluasi hambatan fungsional utama mencatat "
        f"dimensi mengurus diri mandiri berstatus {rd['mengurus_diri']}, serta mobilisasi berjalan terpantau berstatus {rd['berjalan_naik_tangga']}."
    )

# ══════════════════════════════════════════════════════════════════════════════
#  2. FUNGSI PEMBENTUK REASONING / ALASAN KELAYAKAN ADAPTIF
# ══════════════════════════════════════════════════════════════════════════════
def generate_alasan_pkh_adaptif(rd, eligible_pkh):
    if eligible_pkh == 1:
        return (
            f"Warga atas nama {rd['nama']} dinyatakan LAYAK menerima program PKH Plus karena secara kronologis "
            f"telah berusia {rd['umur']} tahun yang memenuhi syarat minimum juknis (70 tahun ke atas). Ditinjau dari aspek ekonomi, "
            f"posisi rumah tangga berada pada desil {rd['desil_nasional']} dengan status keberadaan {rd['status_keberadaan']}, "
            f"yang merupakan klaster prioritas utama jaminan sosial Provinsi Jawa Timur."
        )
    else:
        alasan_tolak = []
        if rd['umur'] < 70:
            alasan_tolak.append(f"usia yang bersangkutan baru {rd['umur']} tahun (belum mencapai batas lansia 70 tahun)")
        if rd['desil_nasional'] > 4:
            alasan_tolak.append(f"tingkat kesejahteraan berada pada desil {rd['desil_nasional']} (melampaui batas desil 4)")
        
        if not alasan_tolak:
            alasan_tolak.append("tidak memenuhi parameter klaster kemiskinan ekstrem desil/DTSEN target")
            
        return f"Warga tidak memenuhi kriteria juknis lantaran {', dan '.join(alasan_tolak)}."

def generate_alasan_aspd_adaptif(rd, eligible_aspd):
    if eligible_aspd == 1:
        hambatan_terdeteksi = []
        if rd['mengurus_diri'] == "Ya, sama sekali tidak bisa":
            hambatan_terdeteksi.append("kehilangan fungsi mandiri total dalam mengurus diri harian")
        if rd['berjalan_naik_tangga'] == "Ya, sama sekali tidak bisa":
            hambatan_terdeteksi.append("hambatan mobilisasi fisik berat (kategori bed-ridden)")
            
        komponen_hambatan = f" dengan indikator {', dan '.join(hambatan_terdeteksi)}" if hambatan_terdeteksi else ""
        
        return (
            f"Warga memenuhi kriteria mutlak program ASPD Jawa Timur. Hasil verifikasi lapangan menunjukkan "
            f"warga mengalami tingkat disabilitas berat{komponen_hambatan} yang mengakibatkan ketergantungan hidup penuh, "
            f"serta didukung kondisi ekonomi prasejahtera di desil {rd['desil_nasional']}."
        )
    else:
        return (
            f"Warga tidak memenuhi syarat program ASPD. Berdasarkan rekaman indikator fungsional, "
            f"dimensi mengurus diri terpantau '{rd['mengurus_diri']}' dan berjalan terpantau '{rd['berjalan_naik_tangga']}', "
            f"sehingga tidak masuk dalam kategori disabilitas berat yang membutuhkan asistensi sosial berkelanjutan."
        )

# ══════════════════════════════════════════════════════════════════════════════
#  3. FUNGSI MERGER UTAMA BERDASARKAN INDEKS LOOKUP NIK
# ══════════════════════════════════════════════════════════════════════════════
def saring_dan_kompres_chunks_strict(chunks):
    if not chunks:
        return ""
        
    cleaned_chunks = []
    for doc in chunks:
        text = str(doc.get("text", "")).strip()
        
        if re.search(r'([a-zA-Z0-9])\1{4,}', text): 
            continue
            
        if len(re.findall(r'(the|and|of|for|this|is|with|to)', text.lower())) > 10:
            continue
            
        lines_terpilih = []
        for line in text.split('\n'):
            line_clean = line.strip()
            if any(k in line_clean.lower() for k in ["sasaran", "kriteria", "penerima", "usia", "desil", "disabilitas", "nominal"]):
                lines_terpilih.append(line_clean)
                
        if lines_terpilih:
            cleaned_chunks.append("\n".join(lines_terpilih))
            
    if not cleaned_chunks and chunks:
        return str(chunks[0].get("text", ""))[:500]
        
    return "\n\n".join(cleaned_chunks)[:1500] 

def merge_dataset_via_nik_lookup(df_reference, file_retrieval_tim_rag, file_output_sft):
    logging.info(f"[-] Membaca dan indexing file RAG masukan: {file_retrieval_tim_rag}")
    
    if not os.path.exists(file_retrieval_tim_rag):
        logging.error(f"[❌] Berkas {file_retrieval_tim_rag} tidak ditemukan!")
        return

    csv_lookup = df_reference.set_index('nik').to_dict(orient='index')

    # SYSTEM PROMPT FORMAT TOON
    system_prompt = (
        "[TASK_KLASIFIKASI_BANTUAN]\n"
        "Anda adalah AI Auditor resmi Dinas Sosial Provinsi Jawa Timur yang bertugas melakukan verifikasi "
        "dan validasi kelayakan penerima manfaat dua program bantuan sosial.\n\n"
        "Tugas Anda: Berdasarkan PROFIL WARGA dan KONTEKS PROGRAM BANTUAN (RETRIEVAL) yang disediakan, "
        "evaluasi kelayakan warga HANYA untuk 2 program utama berikut:\n"
        "1. Asistensi Sosial Penyandang Disabilitas (ASPD)\n"
        "2. PKH Plus (Lanjut Usia 70+)\n\n"
        "=== INSTRUKSI PENTING ===\n"
        "1. Evaluasi hanya 2 program utama di atas secara individual.\n"
        "2. Tentukan status: \"ELIGIBLE\" atau \"TIDAK_ELIGIBLE\".\n"
        "3. Ranking dari yang paling cocok ke yang paling tidak cocok.\n"
        "4. Berikan reasoning yang jelas dan WAJIB mengutip sumber dokumen resmi juknis.\n"
        "5. JANGAN merekomendasikan program bantuan di luar 2 program utama tersebut.\n"
        "6. DILARANG KERAS menyebut Program Sembako, PKH reguler, BPNT, PBI Jaminan Kesehatan, Rutilahu, PIP, Jamkesda, atau bantuan tambahan lainnya.\n\n"
        "=== FORMAT OUTPUT ===\n"
        "Anda WAJIB merespons HANYA dengan TEPAT menggunakan format Toon berikut. Tidak boleh ada markdown (seperti ```toon atau ```) dan dilarang keras menambahkan teks pembuka/penutup.\n\n"
        "Hasil[X]{Kategori,Nilai/Program,Status,Detail/Alasan}:\n"
        "ringkasan_profil,Profil_Warga,-,\"[string konkret berisi umur, desil, status DTSEN, disabilitas/usia lansia, dan kondisi kunci warga]\"\n"
        "rekomendasi,<Nama Program>,<Status>,\"Rank: <Angka> | Dasar Hukum: <Sumber> | Alasan: <Reasoning kelayakan>\"\n"
        "rekomendasi_teknis_bansos,Rencana_Aksi,-,\"[string narasi tunggal (paragraf utuh tanpa objek/poin berlapis) yang menjabarkan rencana aksi operasional, prioritas pemanfaatan dana, mekanisme pendampingan, pengelola bantuan, serta monitoring evaluasi warga di lapangan. Jika warga tidak berhak menerima program bantuan apa pun, maka nilai ini WAJIB disetel null]\"\n"
        "program_tidak_sesuai,<Nama Program>,<Status>,\"Alasan: <Reasoning ketidaksesuaian yang merujuk pada kondisi riil warga dan kriteria dokumen>\"\n\n"
        "=== LARANGAN KERAS ===\n"
        "- Jangan menyalin placeholder seperti \"Nama Program\", \"Rp X.XXX.XXX\", \"dst\", \"rangkuman singkat\", atau \"Penjelasan mengapa\".\n"
        "- Jangan mengosongkan alasan. Semua alasan harus merujuk kondisi riil warga dan kriteria dokumen.\n"
        "- nama_program harus ditulis persis salah satu dari 2 program utama yang disebut di atas."
    )

    records = []
    skipped_by_empty_rag = 0
    skipped_by_missing_nik = 0

    with open(file_retrieval_tim_rag, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
                
            data_rag = json.loads(line)
            
            nik_key = data_rag.get("nik")
            chunks = data_rag.get("retrieved_chunks", [])

            if not chunks or len(chunks) == 0:
                skipped_by_empty_rag += 1
                continue

            if nik_key not in csv_lookup:
                skipped_by_missing_nik += 1
                continue

            row = csv_lookup[nik_key]
            context_dari_tim_rag = saring_dan_kompres_chunks_strict(chunks)

            rd = {
                "nik":                     str(nik_key), 
                "no_kk":                   str(row['no_kk']), 
                "nama":                    str(row['nama']),
                "umur":                    2026 - int(row['tanggal_lahir']),
                "hub_kepala":              decode(user_respon["hub_kepala"], user_respon["hub_kepala_default"], row['id_hub_kepala_keluarga']),
                "status_perkawinan":       decode(user_respon["status_perkawinan"], user_respon["status_perkawinan_default"], row['id_status_perkawinan']),
                "desil_nasional":          int(row['desil_nasional']), 
                "jumlah_anggota_keluarga": int(row['jumlah_anggota_keluarga']),
                "kondisi_gizi":            decode(user_respon["id_kondisi_gizi"], user_respon["id_kondisi_gizi_default"], row['id_kondisi_gizi']),
                "penglihatan":             decode(user_respon["hambatan"], user_respon["hambatan_default"], row['id_penglihatan']),
                "pendengaran":             decode(user_respon["hambatan"], user_respon["hambatan_default"], row['id_pendengaran']),
                "berjalan_naik_tangga":    decode(user_respon["hambatan"], user_respon["hambatan_default"], row['id_berjalan_atau_naik_tangga']),
                "menggunakan_tangan_jari": decode(user_respon["hambatan"], user_respon["hambatan_default"], row['id_menggunakan_tangan_jari']),
                "belajar_intelektual":     decode(user_respon["hambatan"], user_respon["hambatan_default"], row['id_belajar_kemampuan_intelektual']),
                "pengendalian_perilaku":   decode(user_respon["hambatan"], user_respon["hambatan_default"], row['id_pengendalian_perilaku']),
                "berbicara_komunikasi":    decode(user_respon["hambatan"], user_respon["hambatan_default"], row['id_berbicara_komunikasi']),
                "mengurus_diri":           decode(user_respon["hambatan"], user_respon["hambatan_default"], row['id_mengurus_diri']),
                "mengingat_berkonsentrasi":decode(user_respon["hambatan"], user_respon["hambatan_default"], row['id_mengingat_berkonsentrasi']),
                "kesedihan_depresi":       decode(user_respon["hambatan"], user_respon["hambatan_default"], row['id_kesedihan_depresi']),
                "penyakit_menahun":        decode(user_respon["id_penyakit_menahun"], user_respon["id_penyakit_menahun_default"], row['id_penyakit_menahun']),
                "status_dtsen":            str(row['status_dtsen']), 
                "provinsi":                user_respon["provinsi"],
                "kabupaten_kota":          str(row['kabupaten_kota']), 
                "kecamatan":               str(row['kecamatan']), 
                "kelurahan_desa":          str(row['kelurahan_desa']),
                "bansos":                  str(row['bansos']), 
                "status_keberadaan":       decode(user_respon["id_status_keberadaan_keluarga"], user_respon["id_status_keberadaan_keluarga_default"], row['id_status_keberadaan_keluarga']),
                "pbi":                     decode_pbi(row['pbi'])
            }

            eligible_pkh = int(row['eligible_pkh_plus'])
            eligible_aspd = int(row['eligible_aspd'])

            # USER PROMPT FORMAT TOON (DENGAN TAG RETRIEVAL DIBUNGKUS XML)
            user_prompt = (
                "=== PROFIL WARGA ===\n"
                f"- NIK / No. KK     : {rd['nik']} / {rd['no_kk']}\n"
                f"- Nama             : {rd['nama']}\n"
                f"- Umur             : {rd['umur']} tahun\n"
                f"- Hub. Kepala KK   : {rd['hub_kepala']}\n"
                f"- Status Kawin     : {rd['status_perkawinan']}\n"
                f"- Jml. Anggota KK  : {rd['jumlah_anggota_keluarga']} orang\n"
                f"- Desil Nasional   : {rd['desil_nasional']} | Status DTSEN: {rd['status_dtsen']}\n"
                f"- Status Keberadaan: {rd['status_keberadaan']}\n"
                f"- Bansos           : {rd['bansos']}\n"
                f"- PBI Jaminan Kes  : {rd['pbi']}\n"
                f"- Kondisi Gizi     : {rd['kondisi_gizi']}\n"
                f"- Penyakit Menahun : {rd['penyakit_menahun']}\n"
                f"Hambatan Fungsi:\n"
                f"- Penglihatan      : {rd['penglihatan']} | Pendengaran: {rd['pendengaran']}\n"
                f"- Berjalan/Tangga  : {rd['berjalan_naik_tangga']} | Tangan/Jari: {rd['menggunakan_tangan_jari']}\n"
                f"- Belajar/Intelek  : {rd['belajar_intelektual']} | Perilaku: {rd['pengendalian_perilaku']}\n"
                f"- Bicara/Komunikasi: {rd['berbicara_komunikasi']} | Mengurus Diri: {rd['mengurus_diri']}\n"
                f"- Ingatan/Fokus    : {rd['mengingat_berkonsentrasi']} | Sedih/Depresi: {rd['kesedihan_depresi']}\n"
                f"- Wilayah          : {rd['kelurahan_desa']}, Kec. {rd['kecamatan']}, {rd['kabupaten_kota']}, {rd['provinsi']}\n"
                "=== AKHIR PROFIL WARGA ===\n\n"
                "=== KONTEKS DOKUMEN KEBIJAKAN DARI RETRIEVAL ===\n"
                "<dokumen_juknis>\n"
                f"{context_dari_tim_rag}\n"
                "</dokumen_juknis>\n"
                "=== AKHIR KONTEKS DOKUMEN ===\n\n"
                "INSTRUKSI EKSEKUSI:\n"
                "1. Lakukan audit kelayakan secara objektif dengan mencocokkan kriteria pada Profil Warga terhadap aturan di Konteks Dokumen.\n"
                "2. Hasilkan output TEPAT dalam format Toon dengan empat kategori wajib: 'ringkasan_profil', 'rekomendasi', 'rekomendasi_teknis_bansos', dan 'program_tidak_sesuai'.\n"
                "3. Pada baris 'rekomendasi', Anda wajib memuat informasi: rank, dasar hukum, dan alasan kelayakan di dalam kolom Detail/Alasan.\n"
                "4. Pada baris 'program_tidak_sesuai', Anda wajib memuat informasi: alasan ketidaksesuaian di dalam kolom Detail/Alasan.\n"
                "5. Respons hanya berupa teks format Toon valid. Jangan pernah memakai tag markdown pembungkus (seperti ```toon ...), heading teks tambahan di luar struktur, atau placeholder."
            )

            alasan_pkh_dinamis = generate_alasan_pkh_adaptif(rd, eligible_pkh)
            alasan_aspd_dinamis = generate_alasan_aspd_adaptif(rd, eligible_aspd)

            # PEMBENTUKAN STRING TOON UNTUK RESPONSE ASSISTANT
            toon_lines = []
            
            # 1. ringkasan_profil
            profil_teks = build_ringkasan_profil_narasi(rd)
            toon_lines.append(f'ringkasan_profil,Profil_Warga,-,"{profil_teks}"')

            # 2. rekomendasi & 4. program_tidak_sesuai
            rank_counter = 1
            if eligible_aspd == 1:
                detail_aspd = f"Rank: {rank_counter} | Dasar Hukum: Juklak ASPD 2026 | Alasan: {alasan_aspd_dinamis}"
                toon_lines.append(f'rekomendasi,Asistensi Sosial Penyandang Disabilitas (ASPD),ELIGIBLE,"{detail_aspd}"')
                rank_counter += 1
            else:
                detail_aspd = f"Alasan: {alasan_aspd_dinamis}"
                toon_lines.append(f'program_tidak_sesuai,Asistensi Sosial Penyandang Disabilitas (ASPD),TIDAK_ELIGIBLE,"{detail_aspd}"')

            if eligible_pkh == 1:
                detail_pkh = f"Rank: {rank_counter} | Dasar Hukum: Juknis PKH Plus 2026 | Alasan: {alasan_pkh_dinamis}"
                toon_lines.append(f'rekomendasi,PKH Plus (Lanjut Usia 70+),ELIGIBLE,"{detail_pkh}"')
                rank_counter += 1
            else:
                detail_pkh = f"Alasan: {alasan_pkh_dinamis}"
                toon_lines.append(f'program_tidak_sesuai,PKH Plus (Lanjut Usia 70+),TIDAK_ELIGIBLE,"{detail_pkh}"')

            # 3. rekomendasi_teknis_bansos
            ada_bantuan = (eligible_pkh == 1 or eligible_aspd == 1)
            if ada_bantuan:
                program_pilihan = "ASPD Jatim" if eligible_aspd == 1 else "PKH Plus Jatim"
                instansi_pengelola = "Dinas Sosial Kabupaten/Kota setempat" if eligible_aspd == 1 else "Bank Jatim bersama Pendamping PKH"
                nominal_tahapan = "Rp 900.000 per 3 bulan" if eligible_aspd == 1 else "Rp 500.000 per tahap (dengan total alokasi Rp 2.000.000 per tahun untuk 4 kali pencairan)"
                singkatan_pendamping = "ASPD" if eligible_aspd == 1 else "PKH"
                
                rekomendasi_teknis_bansos_narasi = (
                    f"Rekomendasi prioritas pemanfaatan ditujukan untuk pemenuhan kebutuhan dasar pokok, nutrisi gizi, "
                    f"serta layanan kesehatan utama penerima manfaat program {program_pilihan}. Otoritas penyaluran dan "
                    f"pemantauan lapangan berada di bawah koordinasi teknis {instansi_pengelola} dengan pendampingan melekat "
                    f"secara berkala oleh Pendamping Sosial {singkatan_pendamping} untuk menjamin ketepatan penggunaan dana. "
                    f"Alokasi dana bantuan sebesar {nominal_tahapan} wajib diprioritaskan untuk belanja pangan sehat serta biaya kontrol "
                    f"medis rutin, didukung langkah mitigasi berupa edukasi intensif kepala keluarga guna mencegah penyelewengan dana "
                    f"pada pos non-prioritas. Evaluasi dilakukan via uji petik lapangan dan pemutakhiran data verifikasi berkala "
                    f"pada setiap pergantian tahap pencairan guna memastikan hasil audit klasterisasi tetap valid."
                )
                toon_lines.append(f'rekomendasi_teknis_bansos,Rencana_Aksi,-,"{rekomendasi_teknis_bansos_narasi}"')
            else:
                toon_lines.append('rekomendasi_teknis_bansos,Rencana_Aksi,-,null')

            # Menyusun Header Toon Dinamis
            toon_output = f"Hasil[{len(toon_lines)}]{{Kategori,Nilai/Program,Status,Detail/Alasan}}:\n" + "\n".join(toon_lines)

            # Memasukkan ke list data SFT dengan format ChatML Multimodal (List of dicts)
            records.append({
                "messages": [
                    {"role": "system",    "content": [{"type": "text", "text": system_prompt}]},
                    {"role": "user",      "content": [{"type": "text", "text": user_prompt}]},
                    {"role": "assistant", "content": [{"type": "text", "text": toon_output}]}
                ]
            })

    logging.info(f"[⚠️] Total baris dilewati akibat chunk RAG kosong: {skipped_by_empty_rag}")
    logging.info(f"[⚠️] Total baris dilewati akibat NIK tidak klop di CSV: {skipped_by_missing_nik}")
    
    with open(file_output_sft, 'w', encoding='utf-8') as f:
        for item in records:
            # Gunakan ensure_ascii=False agar karakter Indonesia (Toon format) tidak rusak di output jsonl
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    logging.info(f"[✅] Berhasil diekspor: {file_output_sft} ({len(records)} baris)")

# ══════════════════════════════════════════════════════════════════════════════
#  4. MAIN RUNNER EXECUTIVE
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    input_csv = 'data/raw/df_merged_v3.csv'
    
    df_master = pd.read_csv(input_csv, low_memory=False)
    df_master['nik'] = df_master['nik'].astype(str)

    folder_rag = "data/tim_rag"  
    folder_sft = "data/sft_ready"
    os.makedirs(folder_sft, exist_ok=True)

    merge_dataset_via_nik_lookup(df_master, f"{folder_rag}/retrieval_results_train.jsonl", f"{folder_sft}/train_sft.jsonl")
    merge_dataset_via_nik_lookup(df_master, f"{folder_rag}/retrieval_results_val.jsonl",   f"{folder_sft}/val_sft.jsonl")
    merge_dataset_via_nik_lookup(df_master, f"{folder_rag}/retrieval_results_eval.jsonl",  f"{folder_sft}/eval_sft.jsonl")
    
    print("\n[🎯] Selesai! Seluruh berkas dataset SFT RAG biner sudah tersusun sempurna dalam format Toon.")