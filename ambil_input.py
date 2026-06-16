import pandas as pd
import json
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

# ══════════════════════════════════════════════════════════════════════════════
#  1. KONFIGURASI MAPPING DATA
# ══════════════════════════════════════════════════════════════════════════════
user_respon = {
    "provinsi": "Jawa Timur",  
    "hub_kepala": {
        1: "Kepala keluarga", 2: "Istri/suami", 3: "Anak", 4: "Menantu", 
        5: "Cucu", 6: "Orangtua/mertua", 7: "Pembantu/sopir"
    },
    "hub_kepala_default": "Lainnya",
    "status_perkawinan": {
        1: "Belum kawin", 2: "Kawin", 3: "Cerai hidup", 4: "Cerai mati"
    },
    "status_perkawinan_default": "Tidak diketahui",
    "id_kondisi_gizi": {
        1: "Kurang Gizi(Wasting)", 2: "Kerdil(Stunting)", 3: "Tidak ada catatan", 8: "Tidak diketahui"
    },
    "id_kondisi_gizi_default": "Tidak diketahui",
    "id_penyakit_menahun": {
        1: "Tidak ada", 2: "Hipertensi (darah tinggi)", 3: "Rematik", 4: "Asma", 
        5: "Masalah jantung", 6: "Diabetes (kencing manis)", 7: "Tuberkulosis (TBC)", 
        8: "Stroke", 9: "Kanker atau tumor ganas", 10: "Gagal ginjal", 11: "Heamophilia", 
        12: "HIV/AIDS", 13: "Kolesterol tinggi", 14: "Sirosis hati", 15: "Thalasemia", 
        16: "Leukimia", 17: "Alzheimer"
    },
    "id_penyakit_menahun_default": "Tidak diketahui",
    "hambatan": {
        1: "Ya, sama sekali tidak bisa",
        2: "Ya, banyak kesulitan dan membutuhkan bantuan",
        3: "Ya, sedikit kesulitan, tapi tidak membutuhkan bantuan"
    },
    "hambatan_default": "Tidak mengalami kesulitan",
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
    try:
        key = int(val)
        if key == 1: return "Ya"
        elif key == 0: return "Tidak"
    except (ValueError, TypeError): pass
    return "Tidak diketahui"

# ══════════════════════════════════════════════════════════════════════════════
#  2. FUNGSI EKSTRAKSI KE TIM RAG
# ══════════════════════════════════════════════════════════════════════════════
def ekstrak_profil_dari_csv(input_csv, folder_output):
    logging.info(f"[-] Membaca data dari {input_csv}...")
    
    if not os.path.exists(input_csv):
        logging.error(f"[❌] File {input_csv} tidak ditemukan!")
        return
        
    df = pd.read_csv(input_csv, low_memory=False)
    
    # Cleaning dasar
    int_cols = ['tanggal_lahir', 'id_hub_kepala_keluarga', 'id_status_perkawinan', 'desil_nasional',
                'jumlah_anggota_keluarga', 'id_kondisi_gizi', 'id_penglihatan', 'id_pendengaran',
                'id_berjalan_atau_naik_tangga', 'id_menggunakan_tangan_jari', 'id_belajar_kemampuan_intelektual',
                'id_pengendalian_perilaku', 'id_berbicara_komunikasi', 'id_mengurus_diri',
                'id_mengingat_berkonsentrasi', 'id_kesedihan_depresi', 'id_penyakit_menahun',
                'eligible_pkh_plus', 'eligible_aspd', 'id_status_keberadaan_keluarga', 'pbi']
                
    for c in int_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0).astype(int)

    df['nik'] = df['nik'].fillna('').astype(str)
    
    # ── SAMPLING & BALANCING AGAR API RAG TIDAK JEBOL ──
    df_aspd = df[df['eligible_aspd'] == 1]
    df_pkh  = df[(df['eligible_pkh_plus'] == 1) & (df['eligible_aspd'] == 0)]
    df_neg  = df[(df['eligible_pkh_plus'] == 0) & (df['eligible_aspd'] == 0)]

    n_pos_target, n_neg_target = 2500, 5000
    df_balanced = pd.concat([
        df_aspd.sample(n=n_pos_target, random_state=42, replace=True),
        df_pkh.sample(n=min(n_pos_target, len(df_pkh)), random_state=42, replace=len(df_pkh) < n_pos_target),
        df_neg.sample(n=min(n_neg_target, len(df_neg)), random_state=42, replace=len(df_neg) < n_neg_target)
    ]).sample(frac=1, random_state=42).reset_index(drop=True)

    logging.info(f"[-] Total data tersampel untuk dikirim ke tim RAG: {len(df_balanced)} baris")

    records = []
    
    for _, row in df_balanced.iterrows():
        # Mapping Data
        rd = {
            "nik":                     str(row.get('nik', '')),
            "no_kk":                   str(row.get('no_kk', '')),
            "nama":                    str(row.get('nama', 'Tidak Diketahui')),
            "umur":                    2026 - int(row.get('tanggal_lahir', 1980)),
            "hub_kepala":              decode(user_respon["hub_kepala"], user_respon["hub_kepala_default"], row.get('id_hub_kepala_keluarga', 0)),
            "status_perkawinan":       decode(user_respon["status_perkawinan"], user_respon["status_perkawinan_default"], row.get('id_status_perkawinan', 0)),
            "desil_nasional":          int(row.get('desil_nasional', 5)),
            "jumlah_anggota_keluarga": int(row.get('jumlah_anggota_keluarga', 3)),
            "kondisi_gizi":            decode(user_respon["id_kondisi_gizi"], user_respon["id_kondisi_gizi_default"], row.get('id_kondisi_gizi', 0)),
            "penglihatan":             decode(user_respon["hambatan"], user_respon["hambatan_default"], row.get('id_penglihatan', 0)),
            "pendengaran":             decode(user_respon["hambatan"], user_respon["hambatan_default"], row.get('id_pendengaran', 0)),
            "berjalan_naik_tangga":    decode(user_respon["hambatan"], user_respon["hambatan_default"], row.get('id_berjalan_atau_naik_tangga', 0)),
            "menggunakan_tangan_jari": decode(user_respon["hambatan"], user_respon["hambatan_default"], row.get('id_menggunakan_tangan_jari', 0)),
            "belajar_intelektual":     decode(user_respon["hambatan"], user_respon["hambatan_default"], row.get('id_belajar_kemampuan_intelektual', 0)),
            "pengendalian_perilaku":   decode(user_respon["hambatan"], user_respon["hambatan_default"], row.get('id_pengendalian_perilaku', 0)),
            "berbicara_komunikasi":    decode(user_respon["hambatan"], user_respon["hambatan_default"], row.get('id_berbicara_komunikasi', 0)),
            "mengurus_diri":           decode(user_respon["hambatan"], user_respon["hambatan_default"], row.get('id_mengurus_diri', 0)),
            "mengingat_berkonsentrasi":decode(user_respon["hambatan"], user_respon["hambatan_default"], row.get('id_mengingat_berkonsentrasi', 0)),
            "kesedihan_depresi":       decode(user_respon["hambatan"], user_respon["hambatan_default"], row.get('id_kesedihan_depresi', 0)),
            "penyakit_menahun":        decode(user_respon["id_penyakit_menahun"], user_respon["id_penyakit_menahun_default"], row.get('id_penyakit_menahun', 0)),
            "status_dtsen":            str(row.get('status_dtsen', '')),
            "provinsi":                user_respon["provinsi"],
            "kabupaten_kota":          str(row.get('kabupaten_kota', '')),
            "kecamatan":               str(row.get('kecamatan', '')),
            "kelurahan_desa":          str(row.get('kelurahan_desa', '')),
            "bansos":                  str(row.get('bansos', '')),
            "status_keberadaan":       decode(user_respon["id_status_keberadaan_keluarga"], user_respon["id_status_keberadaan_keluarga_default"], row.get('id_status_keberadaan_keluarga', 0)),
            "pbi":                     decode_pbi(row.get('pbi', 0))
        }

        # Merangkai Teks Profil untuk Query RAG
        query_text = (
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
            "=== AKHIR PROFIL WARGA ==="
        )

        records.append({
            "nik": rd['nik'],
            "query_profil": query_text
        })

    # SPLIT DATA (80% Train, 10% Val, 10% Eval)
    t = int(len(records) * 0.8)
    v = int(len(records) * 0.1)
    
    train_records = records[:t]
    val_records = records[t:t+v]
    eval_records = records[t+v:]
    
    os.makedirs(folder_output, exist_ok=True)
    
    def write_jsonl(fp, data_list):
        with open(fp, 'w', encoding='utf-8') as f:
            for item in data_list:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')

    write_jsonl(os.path.join(folder_output, "train_queries.jsonl"), train_records)
    write_jsonl(os.path.join(folder_output, "val_queries.jsonl"), val_records)
    write_jsonl(os.path.join(folder_output, "eval_queries.jsonl"), eval_records)
            
    logging.info(f"[✅] Berhasil! Profil siap dioper ke tim RAG di folder: {folder_output}")
    logging.info(f"   - Train : {len(train_records)} baris")
    logging.info(f"   - Val   : {len(val_records)} baris")
    logging.info(f"   - Eval  : {len(eval_records)} baris")

# ══════════════════════════════════════════════════════════════════════════════
# MAIN RUNNER
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    file_input_csv = "data/raw/df_merged_v3.csv" 
    folder_output_rag = "data/untuk_tim_rag"
    
    ekstrak_profil_dari_csv(file_input_csv, folder_output_rag)